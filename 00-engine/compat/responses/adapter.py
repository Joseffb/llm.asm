#!/usr/bin/env python3
"""Local, stateless Responses facade for the llm.asm text chat endpoint."""
import argparse
import contextlib
import http.client
import ipaddress
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

from protocol import BODY_LIMIT, CALL_PREFIX, OUTPUT_LIMIT, Problem, pack, parse, prepare, proposal, require


def identifier(prefix):
    return prefix + "_" + uuid.uuid4().hex


def chat_frames(source):
    """Both engine servers send one data line per frame and a [DONE] frame."""
    total = 0
    finish = None
    for _ in range(16384):
        line = source.readline(65537)
        total += len(line)
        require(line and len(line) <= 65536 and total <= 4 * 1024 * 1024,
                "Truncated or oversized engine stream", 502)
        line = line.rstrip(b"\r\n")
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "Unexpected engine event", 502)
        data = line[5:].strip()
        if data == b"[DONE]":
            require(finish is not None, "Engine ended without a finish reason", 502)
            yield "finish", finish
            return
        try:
            obj = parse(data.decode())
        except (ValueError, RecursionError) as exc:
            raise Problem("Invalid engine JSON", 502) from exc
        require(isinstance(obj, dict) and "error" not in obj, "Engine stream error", 502)
        choices = obj.get("choices")
        if choices == []:
            usage = obj.get("usage")
            require(isinstance(usage, dict), "Invalid engine usage", 502)
            yield "usage", usage
            continue
        require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
                and choices[0].get("index") == 0 and finish is None, "Unexpected engine choice", 502)
        delta = choices[0].get("delta")
        require(isinstance(delta, dict) and set(delta) <= {"role", "content"} and
                delta.get("role", "assistant") == "assistant", "Expected engine text delta", 502)
        text = delta.get("content", "")
        require(isinstance(text, str), "Invalid engine text", 502)
        if text:
            yield "text", text
        finish = choices[0].get("finish_reason")
        require(finish in (None, "stop", "length"), "Invalid engine finish reason", 502)
    raise Problem("Too many engine frames", 502)


class Response:
    def __init__(self, request, emit, schemas, forced):
        self.emit = emit
        self.sequence = 0
        self.schemas = schemas
        self.forced = forced
        self.inspect_prefix = bool(schemas)
        self.size = 0
        self.pending = ""
        self.parts = []
        self.item = None
        self.state = {"id": identifier("resp"), "object": "response", "created_at": int(time.time()),
                      "model": request["model"], "status": "in_progress", "error": None, "usage": None,
                      "incomplete_details": None, "output": [], "store": False,
                      "parallel_tool_calls": False, "tools": request.get("tools", []),
                      "tool_choice": request.get("tool_choice", "auto"),
                      "instructions": request.get("instructions"),
                      "max_output_tokens": request.get("max_output_tokens", 1024),
                      "metadata": {}, "temperature": None, "top_p": None}

    def event(self, kind, **fields):
        if "output_index" in fields:
            fields["response_id"] = self.state["id"]
        self.emit({"type": "response." + kind, "sequence_number": self.sequence, **fields})
        self.sequence += 1

    def content_event(self, kind, **fields):
        self.event(kind, item_id=self.item["id"], output_index=0, content_index=0, **fields)

    def add_item(self, item):
        self.item = item
        self.state["output"].append(item)
        self.event("output_item.added", output_index=0, item=item)

    def text(self, piece):
        if self.item is None:
            require(not self.forced, "Engine did not propose the required function", 502)
            self.add_item({"id": identifier("msg"), "type": "message", "role": "assistant",
                           "status": "in_progress", "content": []})
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
            self.item["content"].append(part)
            self.content_event("content_part.added", part=part)
        if piece:
            self.parts.append(piece)
            self.content_event("output_text.delta", delta=piece, logprobs=[])

    def append(self, piece):
        self.size += len(piece.encode())
        require(self.size <= OUTPUT_LIMIT, "Engine output exceeds byte limit", 502)
        if self.inspect_prefix:
            self.pending += piece
            if CALL_PREFIX.startswith(self.pending) or self.pending.startswith(CALL_PREFIX):
                return
            self.inspect_prefix = False
            piece, self.pending = self.pending, ""
        self.text(piece)

    def usage(self, usage):
        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        require(all(type(usage.get(k)) is int and usage[k] >= 0 for k in fields), "Invalid engine usage", 502)
        details = usage.get("prompt_tokens_details", {})
        require(isinstance(details, dict), "Invalid engine usage details", 502)
        cached = details.get("cached_tokens", 0)
        require(type(cached) is int and 0 <= cached <= usage["prompt_tokens"], "Invalid cached token count", 502)
        self.state["usage"] = {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
                               "total_tokens": usage["total_tokens"], "input_tokens_details": {"cached_tokens": cached},
                               "output_tokens_details": {"reasoning_tokens": 0}}

    def finish(self, reason):
        status = "incomplete" if reason == "length" else "completed"
        framed = self.inspect_prefix and self.pending.startswith(CALL_PREFIX)
        if framed and status == "completed":
            name, arguments = proposal(self.pending, self.schemas)
            self.add_item({"type": "function_call", "id": identifier("fc"), "call_id": identifier("call"),
                           "name": name, "arguments": "", "status": "in_progress"})
            self.event("function_call_arguments.delta", item_id=self.item["id"], output_index=0, delta=arguments)
            self.item["arguments"] = arguments
            self.event("function_call_arguments.done", item_id=self.item["id"], output_index=0,
                       name=name, arguments=arguments)
        elif not framed and not (self.forced and status == "incomplete" and self.item is None):
            self.text(self.pending)
            part = self.item["content"][0]
            part["text"] = "".join(self.parts)
            self.content_event("output_text.done", text=part["text"], logprobs=[])
            self.content_event("content_part.done", part=part)
        if self.item:
            self.item["status"] = status
            self.event("output_item.done", output_index=0, item=self.item)
        if status == "incomplete":
            self.state["incomplete_details"] = {"reason": "max_output_tokens"}
        self.state["status"] = status
        self.event(status, response=self.state)

    def fail(self, message):
        self.state["status"] = "failed"
        self.state["error"] = {"code": "server_error", "message": message}
        self.event("failed", response=self.state)


@contextlib.contextmanager
def upstream(host, port, seconds, peer):
    """Interrupt blocked reads on client disconnect or deadline, including before headers."""
    deadline = time.monotonic() + seconds
    conn = http.client.HTTPConnection(host, port, timeout=min(10, seconds))
    with contextlib.closing(conn):
        conn.connect()
        remote = conn.sock  # http.client can detach this socket after receiving Connection: close.
        remote.settimeout(seconds)
        done = threading.Event()

        def monitor():
            while not done.wait(.1):
                try:
                    readable, _, _ = select.select([peer], [], [], 0)
                    if time.monotonic() < deadline and (not readable or peer.recv(1, socket.MSG_PEEK)):
                        continue
                except OSError:
                    pass
                with contextlib.suppress(OSError):
                    remote.shutdown(socket.SHUT_RDWR)
                return

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        try:
            yield conn
        finally:
            done.set()
            monitor_thread.join()


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def handle(self):
        # Cover both header parsing in the stdlib and our bounded body read with one deadline.
        self.intake_deadline = time.monotonic() + self.server.request_timeout

        def expire():
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)

        self.intake_timer = threading.Timer(self.server.request_timeout, expire)
        self.intake_timer.start()
        try:
            super().handle()
        except OSError:
            if time.monotonic() < self.intake_deadline:
                raise
        finally:
            self.intake_timer.cancel()
            self.intake_timer.join()

    def log_message(self, *args):
        pass  # Inputs, arbitrary URL paths and authentication stay out of logs.

    def json(self, status, value):
        data = pack(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.json(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error",
                                     "code": None, "param": None}})

    def do_GET(self):
        if self.path == "/v1/models":
            self.json(200, {"object": "list", "data": [{"id": self.server.model, "object": "model",
                                                        "created": 0, "owned_by": "local"}]})
        else:
            self.error(404, "Unknown route")

    def sse(self, event):
        self.wfile.write(("event: " + event["type"] + "\ndata: " + pack(event) + "\n\n").encode())
        self.wfile.flush()

    def read_request(self):
        require(self.path == "/v1/responses", "Unknown route", 404)
        require(self.headers.get_content_type() == "application/json", "Expected application/json", 415)
        lengths = self.headers.get_all("Content-Length", [])
        require("Transfer-Encoding" not in self.headers and len(lengths) == 1 and
                len(lengths[0]) <= 10 and lengths[0].isascii() and lengths[0].isdigit(),
                "Expected one Content-Length")
        size = int(lengths[0])
        require(size <= BODY_LIMIT, "Request exceeds byte limit", 413)
        body = self.rfile.read(size)
        require(len(body) == size, "Truncated request")
        try:
            return parse(body.decode())
        except (ValueError, RecursionError) as exc:
            raise Problem("Invalid UTF-8 JSON request") from exc

    def do_POST(self):
        streaming = False
        try:
            req = self.read_request()
            self.intake_timer.cancel()
            self.intake_timer.join()
            require(time.monotonic() < self.intake_deadline, "Request intake timed out", 408)
            body, schemas, forced = prepare(req, self.server.model)
            response = Response(req, self.sse if req.get("stream") else lambda event: None, schemas, forced)
            with upstream(self.server.upstream_host, self.server.upstream_port,
                          self.server.generation_timeout, self.connection) as conn:
                conn.request("POST", "/v1/chat/completions", body,
                             {"Content-Type": "application/json", "Connection": "close"})
                with conn.getresponse() as source:
                    require(source.status == 200, f"Engine returned HTTP {source.status}", 502)
                    require(source.headers.get_content_type() == "text/event-stream", "Expected engine SSE", 502)
                    if req.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        streaming = True
                    response.event("created", response=response.state)
                    response.event("in_progress", response=response.state)
                    for kind, value in chat_frames(source):
                        if kind == "text":
                            response.append(value)
                        elif kind == "usage":
                            response.usage(value)
                        else:
                            response.finish(value)
            if not streaming:
                self.json(200, response.state)
        except (Problem, OSError, http.client.HTTPException) as exc:
            status = exc.status if isinstance(exc, Problem) else 502
            message = str(exc) if isinstance(exc, Problem) else "Engine or client connection interrupted"
            with contextlib.suppress(OSError):
                if streaming:
                    response.fail(message)
                else:
                    self.error(status, message)


def local_ipv4(host):
    try:
        address = ipaddress.IPv4Address(host)
    except ipaddress.AddressValueError as exc:
        raise ValueError("Expected a numeric loopback or RFC1918 IPv4 upstream host") from exc
    networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if not address.is_loopback and not any(address in ipaddress.IPv4Network(net) for net in networks):
        raise ValueError("Expected a numeric loopback or RFC1918 IPv4 upstream host")
    return str(address)


class Facade(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    request_timeout = 15

    def __init__(self, port, upstream_port, model, upstream_host="127.0.0.1", generation_timeout=300):
        self.upstream_host = local_ipv4(upstream_host)
        if type(generation_timeout) is not int or not 1 <= generation_timeout <= 3600:
            raise ValueError("Generation timeout must be 1..3600 seconds")
        self.generation_timeout = generation_timeout
        self.model = model
        self.upstream_port = upstream_port
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, client_address):
        if self.slots.acquire(blocking=False):
            try:
                super().process_request(request, client_address)
            except BaseException:
                self.slots.release()
                raise
        else:
            try:
                request.sendall(b"HTTP/1.0 503 Busy\r\nContent-Length: 0\r\n\r\n")
            finally:
                self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8081)
    cli.add_argument("--upstream-port", type=int, default=8080)
    cli.add_argument("--upstream-host", default="127.0.0.1", help="numeric IPv4 loopback or RFC1918 LAN address")
    cli.add_argument("--generation-timeout", type=int, default=300, help="generation deadline in seconds (1..3600)")
    cli.add_argument("--model", required=True, help="model ID served by the engine")
    args = cli.parse_args()
    if not (0 <= args.port <= 65535 and 1 <= args.upstream_port <= 65535 and
            0 < len(args.model.encode()) <= 255 and
            (args.upstream_host != "127.0.0.1" or args.port != args.upstream_port)):
        cli.error("Expected valid ports, distinct local endpoints, and a model ID of 1..255 UTF-8 bytes")
    try:
        server = Facade(args.port, args.upstream_port, args.model, args.upstream_host, args.generation_timeout)
    except ValueError as exc:
        cli.error(str(exc))
    with server:
        print(f"Responses listening on http://127.0.0.1:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
