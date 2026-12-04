# Local Responses adapter

This optional Python 3.9+ service exposes `POST /v1/responses` and `GET /v1/models` on IPv4 loopback. It translates each generation into one streaming request to the configured engine's `/v1/chat/completions`. The assembly server and engine ABI keep their existing build and protocol. Python's standard library is sufficient.

## Run

Start a compatible chat engine first. For a transport check on Linux x86-64 with NASM and GNU ld, run these commands from the repository root in one terminal.

```sh
make -C 00-engine/runtime/http-server
00-engine/runtime/http-server/build/asm-llm-server --mock --model mock --port 8080
```

Run the facade from the repository root in a second terminal.

```sh
python3 00-engine/compat/responses/adapter.py --model mock --upstream-port 8080 --port 8081
```

```sh
curl -N http://127.0.0.1:8081/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock","input":"Hello","stream":true,"store":false,"max_output_tokens":64}'
```

The mock echoes prompt bytes. For generated answers, set `--model` to the running engine's model ID. The facade always listens on IPv4 loopback. For a separate bare-metal inference box, run the facade on the client computer and supply the box's numeric private IPv4 address and port. For example, if the engine has address `192.168.1.50`:

```sh
python3 00-engine/compat/responses/adapter.py --model local-model \
  --upstream-host 192.168.1.50 --upstream-port 8080 --generation-timeout 600
```

The upstream defaults to `127.0.0.1` and accepts numeric loopback or RFC1918 IPv4 addresses only. The command-line operator selects the destination, and the LAN hop carries plaintext HTTP. The facade performs no service discovery, cloud fallback, redirect, retry, or credential forwarding. It accepts local callers without authentication. Ctrl-C stops the facade.

## Client contract

Set the client's Responses base URL to `http://127.0.0.1:8081/v1` and use the configured model ID. Set native reasoning controls off. Clients requiring an API key for construction can use a dummy string. Disable client retries when testing a single inference.

| Input | Supported behavior |
| --- | --- |
| `input`, `instructions` | A string or ordered array of text messages. String content and arrays of `input_text` / `output_text` are supported. Developer instructions map to the engine's system role. |
| `stream` | Omit or set false for one JSON response. True sends Responses SSE with sequence numbers, output indices, item IDs, text deltas and a terminal response event. |
| `tools`, `tool_choice` | Function tools with object arguments. Choices are `auto`, `none`, `required`, or a named function. Each response may propose one call, including when the client permits parallel calls. |
| `store`, history | Omit or set false. Replay messages, function calls and matching function outputs in `input` for every request. Opaque reasoning history and the encrypted-reasoning include hint are accepted as replay metadata and omitted from the engine prompt. |
| `prompt_cache_key` | Accepted as an advisory hint. The assembly server owns any prefix-cache behavior. |
| `max_output_tokens` | Integer 1–2048, default 1024. Engine `length` yields `incomplete` with reason `max_output_tokens`. |
| `usage` | Reported engine token counts when present. Bare-metal SSE can omit usage, in which case the response contains `null`. |

Requests to create stored responses, continue using `previous_response_id`, set native reasoning effort, use images, supply hosted tools, or request structured text formats receive explicit errors. The facade keeps no per-user conversation state.

### Function calls and replay

The facade adds a system message listing function names, descriptions and argument schemas. To propose a function, the model must emit the literal prefix `LLM_ASM_FUNCTION_CALL ` (including the space), immediately followed by a single JSON object. For example:

```text
LLM_ASM_FUNCTION_CALL {"name":"weather","arguments":{"city":"Paris"}}
```

Plain text streams as soon as it differs from the reserved prefix. A framed proposal is buffered until the engine finishes. The facade checks its name, object arguments, and schema before emitting a `function_call` with distinct item and call IDs and a complete arguments delta. Malformed or undeclared calls fail the response. A length-truncated framed proposal produces an incomplete response with no call. Selection and argument quality depend on the model following the prompt.

Supported schema keywords are `type` (one standard JSON type), `properties`, `required`, boolean `additionalProperties`, `items`, scalar `enum`, and `description`. Nested schemas may be up to 12 levels deep. Unsupported keywords fail request validation. Fractional or exponent-form JSON numbers must round-trip through the adapter without changing their decimal value. A model proposal containing an underflowed or rounded argument fails before the client receives a function call. The client owns tool execution and decides whether to honor each proposal.

With an existing Python OpenAI SDK, this example executes a fixed local fixture result. Use the model ID you configured in place of `local-model`. The second request includes the first request's input, its output item, and the result keyed by `call_id`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="local", max_retries=0)
tool = {
    "type": "function", "name": "weather", "description": "Look up local weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False},
}
history = [{"role": "user", "content": "What is the weather in Paris?"}]
options = dict(model="local-model", store=False, tools=[tool])
first = client.responses.create(input=history, tool_choice="required", **options)
call, = first.output
assert call.type == "function_call" and call.name == "weather"
history.extend([call.model_dump(exclude_none=True),
                {"type": "function_call_output", "call_id": call.call_id, "output": "Sunny, 18 C"}])
for event in client.responses.create(input=history, stream=True, tool_choice="none", **options):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type in ("response.failed", "response.incomplete"):
        print(event.response.status)
```

### Bounds and failures

The facade accepts fixed-length UTF-8 JSON requests up to 64 KiB. Each connection has 15 seconds from handler startup to deliver its headers and complete request body. After translation, chat input is limited to 64 messages, 16,383 total UTF-8 content bytes and 23 KiB serialized chat JSON. Tool definitions, instructions and replayed outputs count toward these limits. These bounds reserve space for HTTP headers in the bare-metal 24 KiB receive buffer. Generated text is capped at 32 KiB, upstream SSE lines at 64 KiB, and upstream wire data at 4 MiB per request. Up to eight requests are handled concurrently.

Invalid requests return JSON errors before contacting the engine. An unavailable engine, upstream HTTP error, malformed generation, output overflow, missing finish reason or premature EOF yields HTTP 502, or `response.failed` if SSE headers have already been sent. A valid stream requires both a finish reason and the upstream `[DONE]` marker. The downstream terminal event is `response.completed`, `response.incomplete`, or `response.failed`. Client disconnection closes the upstream generation socket. Clients must keep their write side open while receiving results. A TCP write-half close signals cancellation, even if the client can still read. The default upstream generation deadline is 300 seconds, including cold prefill. Set `--generation-timeout` to 1–3600 seconds. The initial TCP connect uses the shorter of 10 seconds and the configured deadline.

## Verify

```sh
python3 -m unittest discover -s 00-engine/compat/responses -v
```

The suite drives real loopback HTTP through the facade to a deterministic text-only chat fixture. It gates the backend's second delta on reception of the first, replays a call and its result, and closes a client while the engine stalls. The fixture verifies protocol behavior. Physical GPU inference, real model tool selection, and model throughput need a separate engine run.

See the [assembly HTTP server](../../runtime/http-server/README.md), [bare-metal chat implementation](../../baremetal/net/http_openai.inc), [Responses streaming events](https://developers.openai.com/api/reference/resources/responses/streaming-events), and [function-calling guide](https://developers.openai.com/api/docs/guides/function-calling).
