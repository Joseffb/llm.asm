"""Local wire tests. No model, credentials, network service or SDK required."""
import contextlib
import http.client
import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from adapter import Facade, local_ipv4
from protocol import CALL_PREFIX

TOOL = {"type": "function", "name": "weather", "strict": True, "description": "Local weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"], "additionalProperties": False}}


def packet(content=None, finish=None):
    delta = {} if content is None else {"content": content}
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, data, self.headers))
        self.send_response(self.server.status)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for frame in self.server.frames:
                if callable(frame):
                    frame(self)
                    continue
                wire = frame if isinstance(frame, bytes) else json.dumps(frame).encode()
                self.wfile.write(b"data: " + wire + b"\n\n")
                self.wfile.flush()
        except OSError:
            pass


@contextlib.contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.backend = self.stack.enter_context(running(ThreadingHTTPServer(("127.0.0.1", 0), Backend)))
        self.backend.requests = []
        self.backend.status = 200
        self.frames("Paris")
        self.facade = self.stack.enter_context(running(Facade(0, self.backend.server_port, "local")))
        self.base = {"model": "local", "input": "hello", "store": False}

    def frames(self, *chunks, finish="stop"):
        self.backend.frames = [packet(chunk) for chunk in chunks] + [packet(finish=finish), b"[DONE]"]

    def post(self, **fields):
        conn = http.client.HTTPConnection("127.0.0.1", self.facade.server_port, timeout=3)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/responses", json.dumps(dict(self.base, **fields)),
                     {"Content-Type": "application/json", "Authorization": "Bearer synthetic"})
        return conn.getresponse()

    def events(self, response):
        return [json.loads(line[6:]) for line in response if line.startswith(b"data: ")]

    def test_legacy_text(self):
        response = self.post()
        self.assertEqual(response.status, 200)
        data = json.load(response)
        self.assertEqual(data["output"][0]["content"][0]["text"], "Paris")
        path, request, headers = self.backend.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(request["messages"], [{"role": "user", "content": "hello"}])
        self.assertNotIn("Authorization", headers)

    def test_incremental_even_with_tools(self):
        release = threading.Event()
        self.addCleanup(release.set)
        wait_results = []
        self.backend.frames = [packet("Par"), lambda h: wait_results.append(release.wait(2)), packet("is"),
                               packet(finish="stop"), b"[DONE]"]
        events = []
        for line in self.post(stream=True, tools=[TOOL]):
            if line.startswith(b"data: "):
                event = json.loads(line[6:])
                events.append(event)
                if event.get("delta") == "Par":
                    release.set()
        self.assertEqual(wait_results, [True], "upstream timed out before the first client delta")
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual([e["type"].removeprefix("response.") for e in events], [
            "created", "in_progress", "output_item.added", "content_part.added", "output_text.delta",
            "output_text.delta", "output_text.done", "content_part.done", "output_item.done", "completed"])
        self.assertEqual(events[-1]["response"]["output"][0]["id"], events[2]["item"]["id"])
        self.assertTrue(all(e.get("output_index", 0) == 0 for e in events))

    def test_stateless_tool_round_trip(self):
        args = {"city": "Paris"}
        self.frames(CALL_PREFIX[:2], CALL_PREFIX[2:] + json.dumps({"name": "weather", "arguments": args}))
        history = [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Brief"}]},
                   {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]}]
        events = self.events(self.post(input=history, stream=True, tools=[TOOL]))
        self.assertEqual([e["type"] for e in events][2:-1], [
            "response.output_item.added", "response.function_call_arguments.delta",
            "response.function_call_arguments.done", "response.output_item.done"])
        call, = events[-1]["response"]["output"]
        self.assertEqual(json.loads(call["arguments"]), args)
        self.assertNotEqual(call["call_id"], call["id"])
        self.assertIn('"properties"', self.backend.requests[0][1]["messages"][0]["content"])
        history.extend([call, {"type": "function_call_output", "call_id": call["call_id"], "output": "sunny"}])
        self.frames("Sunny.")
        response = json.load(self.post(input=history, tools=[TOOL], prompt_cache_key="test"))
        self.assertEqual(response["output"][0]["content"][0]["text"], "Sunny.")
        messages = self.backend.requests[-1][1]["messages"]
        self.assertEqual([m["role"] for m in messages[-2:]], ["assistant", "user"])
        self.assertIn(call["call_id"], messages[-1]["content"])
        self.assertIn("sunny", messages[-1]["content"])
        self.assertIn(call["call_id"], messages[-2]["content"])

    def test_finish_length_and_broken_streams(self):
        self.frames("partial", finish="length")
        terminal = self.events(self.post(stream=True))[-1]
        self.assertEqual(terminal["type"], "response.incomplete")
        self.assertEqual(terminal["response"]["incomplete_details"]["reason"], "max_output_tokens")
        for frames in ([packet("partial")], [packet("partial"), b"[DONE]"], [packet(finish="stop")],
                       [packet("x" * 32769), packet(finish="stop"), b"[DONE]"], [b"{bad"], [{"error": {}}]):
            self.backend.frames = frames
            with self.subTest(frames=str(frames)[:30]):
                self.assertEqual(self.events(self.post(stream=True))[-1]["type"], "response.failed")
                self.assertEqual(self.post().status, 502)

    def test_validation(self):
        for fields in ({"store": True}, {"previous_response_id": "r"}, {"input": [{"type": "item_reference"}]},
                       {"tools": [{"type": "web_search"}]}, {"max_output_tokens": 2049},
                       {"input": "x" * 16384}, {"input": [{"type": "function_call_output", "call_id": "bad", "output": "x"}]}):
            with self.subTest(fields=str(fields)[:50]):
                self.assertIn(self.post(**fields).status, (400, 413))
        self.assertEqual(self.backend.requests, [])

    def test_limits_usage_and_replayed_assistant(self):
        text = "é" * 8191 + "!"
        self.backend.frames = [packet("ok"), packet(finish="stop"), {"choices": [], "usage": {
            "prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11,
            "prompt_tokens_details": {"cached_tokens": 2}}}, b"[DONE]"]
        result = json.load(self.post(input=text, max_output_tokens=1))
        self.assertEqual(self.backend.requests[-1][1]["messages"][0]["content"], text)
        self.assertEqual(result["usage"]["input_tokens_details"], {"cached_tokens": 2})
        history = [{"type": "reasoning", "id": "rs_0", "encrypted_content": "opaque", "summary": []},
                   result["output"][0], {"role": "user", "content": "again"}]
        self.assertEqual(self.post(input=history, include=["reasoning.encrypted_content"]).status, 200)
        self.assertEqual(self.backend.requests[-1][1]["messages"][0], {"role": "assistant", "content": "ok"})
        for history in ("é" * 8192, [{"role": "user", "content": "x"}] * 65, "x" * 65536, "\x00" * 16383):
            self.assertEqual(self.post(input=history).status, 413)

    def test_forced_tool_and_truncated_proposal(self):
        self.frames(CALL_PREFIX + '{"name":"wea', finish="length")
        response = json.load(self.post(tools=[TOOL], tool_choice="required"))
        self.assertEqual((response["status"], response["output"]), ("incomplete", []))
        self.frames("plain text")
        self.assertEqual(self.post(tools=[TOOL], tool_choice={"type": "function", "name": "weather"}).status, 502)
        self.frames(CALL_PREFIX + '{"name":"weather","arguments":{"city":"Nice"}}')
        self.assertEqual(json.load(self.post(tools=[TOOL], tool_choice="none"))["output"][0]["type"], "message")

    def test_invalid_tool_proposal(self):
        for value in ({"name": "unknown", "arguments": {}}, {"name": "weather", "arguments": {"city": 5}},
                      {"name": "weather", "arguments": {"city": "Paris", "extra": True}}):
            self.frames(CALL_PREFIX + json.dumps(value))
            self.assertEqual(self.post(tools=[TOOL]).status, 502)

    def test_tool_argument_decimal_precision(self):
        tool = {"type": "function", "name": "measure", "parameters": {
            "type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]}}
        def measure(number):
            self.frames(CALL_PREFIX + '{"name":"measure","arguments":{"value":' + number + '}}')
            return self.post(tools=[tool])
        for number in ("1e-400", "1.234567890123456789"):
            with self.subTest(number=number):
                self.assertEqual(measure(number).status, 502)
        call, = json.load(measure("1.23456789"))["output"]
        self.assertEqual(call["arguments"], '{"value":1.23456789}')

    def test_numeric_enum_uses_emitted_decimal_value(self):
        def propose(member, number):
            tool = {"type": "function", "name": "measure", "parameters": {
                "type": "object", "properties": {"n": {"type": "number", "enum": [member]}},
                "required": ["n"]}}
            self.frames(CALL_PREFIX + '{"name":"measure","arguments":{"n":' + number + '}}')
            return self.post(tools=[tool])
        self.assertEqual(propose(99999999999999991611392, "1e23").status, 502)
        for member, number in ((10**23, "1e23"), (2.0, "2"), (3, "3.0")):
            with self.subTest(member=member, number=number):
                self.assertEqual(propose(member, number).status, 200)
        self.assertEqual(propose(True, "1").status, 502)

    def test_request_intake_deadline(self):
        self.facade.request_timeout = .2
        # A single unfinished request must release its socket without entering inference.
        for partial in (b"POST /v1/responses HTTP/1.1\r\nContent-Type: ",
                        b"POST /v1/responses HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 128\r\n\r\n{"):
            with socket.create_connection(self.facade.server_address, timeout=1) as conn:
                conn.sendall(partial)
                self.assertEqual(conn.recv(1), b"")
        self.assertFalse(self.backend.requests)
        self.assertEqual(self.post().status, 200)

    def test_disconnect_cancels_stalled_generation(self):
        closed = threading.Event()
        def observe(handler):
            handler.connection.settimeout(2)
            if handler.connection.recv(1) == b"":
                closed.set()
        self.backend.frames = [packet("first"), observe]
        response = self.post(stream=True)
        for line in response:
            if b'response.output_text.delta' in line:
                break
        response.close()
        self.assertTrue(closed.wait(2), "facade did not close idle upstream on downstream disconnect")

    def test_upstream_configuration(self):
        for host in ("127.0.0.1", "10.2.3.4", "172.16.0.1", "172.31.255.254", "192.168.1.10"):
            self.assertEqual(local_ipv4(host), host)
        for host in ("8.8.8.8", "example.com", "localhost", "172.32.0.1", "169.254.1.1", "0.0.0.0", "::1"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                Facade(0, self.backend.server_port, "local", host)
        for timeout in (0, 3601):
            with self.assertRaises(ValueError):
                Facade(0, self.backend.server_port, "local", generation_timeout=timeout)
        self.assertEqual(self.facade.generation_timeout, 300)

    def test_generation_deadline(self):
        facade = Facade(0, self.backend.server_port, "local", generation_timeout=1)
        self.facade = self.stack.enter_context(running(facade))
        release = threading.Event()
        self.addCleanup(release.set)
        self.backend.frames = [lambda h: release.wait(3)]
        events = self.events(self.post(stream=True))
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertEqual(len(self.backend.requests), 1)

    def test_no_redirect_or_retry(self):
        self.backend.status = 302
        self.assertEqual(self.post().status, 502)
        self.assertEqual(len(self.backend.requests), 1)


if __name__ == "__main__":
    unittest.main()
