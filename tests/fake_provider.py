# SPDX-License-Identifier: Apache-2.0
"""A local HTTP server that answers like OpenAI Chat Completions and Anthropic Messages.

Behaviour, for both formats:
- tools offered and the last message is not a tool result: the reply calls the first tool
  with {"query": <last user text>};
- otherwise: a text reply "echo: <last text>".
- model names starting with "err-" return errors: err-429, err-401, err-500, err-context, err-budget,
  err-model-access (OpenAI's 403 for a model the key's project may not use).
- the model "slow-stream", streamed, sends 40 chunks 0.2 seconds apart.
- the model "refuses-max-tokens" answers max_tokens with OpenAI's 400 for its newer models.
Every request is recorded in FakeProvider.requests as (path, headers, body).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

ERRORS = {
    "err-429": (429, "Rate limit reached for requests"),
    "err-401": (401, "Incorrect API key provided"),
    "err-500": (500, "The server had an error"),
    "err-context": (400, "This model's maximum context length is 8192 tokens"),
    "err-budget": (429, "Budget exceeded for project payments"),
}


# The thinking block the fake streams when thinking is on; it must come back exactly like this.
THINKING_BLOCK = {
    "type": "thinking",
    "thinking": "Check the refunds.",
    "signature": "YWNtZS1zaWduYXR1cmUtMDAx",
}  # base64, as Anthropic sends it


def _last_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        c = m.get("content")
        if isinstance(c, str) and c:
            return c
        if isinstance(c, list):
            for part in c:
                if part.get("type") == "text":
                    return part["text"]
                if part.get("type") == "tool_result":
                    return str(part.get("content"))
    return ""


class FakeProvider:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.connections: list[tuple] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                owner.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                owner.connections.append(self.client_address)
                model = body.get("model", "")
                bare = model.split("/")[-1]
                if bare in ("malformed-json", "stream-html", "stream-json", "stream-redirect", "malformed-stream"):
                    raw = b"not JSON" if bare == "malformed-json" else b"<html>proxy page</html>"
                    status, content_type = 200, "application/json"
                    if bare == "stream-html":
                        content_type = "text/html"
                    elif bare == "stream-redirect":
                        status = 302
                    elif bare == "malformed-stream":
                        raw, content_type = b"data: not JSON\n\n", "text/event-stream"
                    self.send_response(status)
                    self.send_header("content-type", content_type)
                    self.send_header("content-length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if bare == "malformed-shape":
                    return self._json(200, {"choices": [42]})
                if bare == "refuses-max-tokens" and "max_tokens" in body:
                    message = "Unsupported parameter: 'max_tokens' is not supported with this model. "
                    message += "Use 'max_completion_tokens' instead."
                    error = {"message": message, "type": "invalid_request_error", "param": "max_tokens"}
                    return self._json(400, {"error": {**error, "code": "unsupported_parameter"}})
                if bare == "cached-cost":
                    return self._json(
                        200,
                        {
                            "model": bare,
                            "choices": [{"message": {"content": "cached"}}],
                            "usage": {
                                "prompt_tokens": 1200,
                                "completion_tokens": 10,
                                "prompt_tokens_details": {"cached_tokens": 1000, "cache_creation_tokens": 100},
                            },
                        },
                    )
                if bare == "err-model-access":
                    message = f"Project `proj_acme` does not have access to model `{bare}`"
                    error = {"message": message, "type": "invalid_request_error", "param": None}
                    return self._json(403, {"error": {**error, "code": "model_not_found"}})
                if bare in ERRORS:
                    status, message = ERRORS[bare]
                    return self._json(status, {"error": {"message": message, "type": "error"}})
                if self.path.endswith(("/count_tokens", "/input_tokens")):
                    if bare == "no-count":  # a provider without a count endpoint
                        return self._json(404, {"error": {"message": "not found", "type": "error"}})
                    return self._json(200, {"object": "response.input_tokens", "input_tokens": 42})
                if self.path.endswith("/responses"):
                    text = "ok:" + str(body.get("input"))[:20]
                    return self._json(
                        200,
                        {
                            "id": "resp_1",
                            "object": "response",
                            "model": bare,
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": text}],
                                }
                            ],
                            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                        },
                    )
                if self.path.endswith("/messages"):
                    return self._anthropic(body)
                if self.path.endswith("/embeddings"):
                    return self._embeddings(body)
                return self._openai(body)

            # -- helpers ---------------------------------------------------------------
            def _json(self, status: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                if status >= 400:
                    self.send_header("x-request-id", "acme-request-id")
                    self.send_header("retry-after", "3")
                self.end_headers()
                self.wfile.write(raw)

            def _sse(self, events: list[str], delay: float = 0.0) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("connection", "close")
                self.close_connection = True
                self.end_headers()
                for e in events:
                    self.wfile.write(e.encode())
                    self.wfile.flush()
                    if delay:
                        time.sleep(delay)

            def _embeddings(self, body: dict[str, Any]) -> None:
                # One small vector per input, its first number the input's length; 3 tokens per input.
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                size = int(body.get("dimensions") or 3)
                data = [
                    {"object": "embedding", "index": i, "embedding": [float(len(str(x)))] + [0.5] * (size - 1)}
                    for i, x in enumerate(inputs)
                ]
                tokens = 3 * len(inputs)
                return self._json(
                    200,
                    {
                        "object": "list",
                        "model": body["model"],
                        "data": data,
                        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                    },
                )

            def _openai(self, body: dict[str, Any]) -> None:
                if body["model"].split("/")[-1] == "stream-error":
                    return self._sse(
                        [
                            'data: {"choices": [{"delta": {"content": "partial"}}]}\n\n',
                            'data: {"error": {"message": "Rate limit reached", "status_code": 429}}\n\n',
                            "data: [DONE]\n\n",
                        ]
                    )
                model = body["model"].split("/")[-1]
                if model == "empty-stream":
                    return self._sse(["data: [DONE]\n\n"])
                if model in ("truncated-stream", "truncated-done", "truncated-usage", "usage-only", "truncated-multi"):
                    events = []
                    if model != "usage-only":
                        events.append('data: {"choices": [{"index": 0, "delta": {"content": "partial"}}]}\n\n')
                    if model == "truncated-multi":
                        events.append(
                            'data: {"choices": [{"index": 1, "delta": {"content": "complete"}, "finish_reason": "stop"}]}\n\n'
                        )
                    if model in ("truncated-usage", "usage-only"):
                        events.append(
                            'data: {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}\n\n'
                        )
                    if model in ("truncated-done", "usage-only"):
                        events.append("data: [DONE]\n\n")
                    return self._sse(events)
                messages = body.get("messages", [])
                text = _last_text(messages)
                call = body.get("tools") and messages and messages[-1].get("role") != "tool"
                if body.get("stream"):
                    events = []
                    if call:
                        name = body["tools"][0]["function"]["name"]
                        args = json.dumps({"query": text})
                        events.append(
                            {
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_1",
                                                    "type": "function",
                                                    "function": {"name": name, "arguments": ""},
                                                }
                                            ],
                                        },
                                    }
                                ]
                            }
                        )
                        for i in range(0, len(args), 7):
                            events.append(
                                {
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [{"index": 0, "function": {"arguments": args[i : i + 7]}}]
                                            },
                                        }
                                    ]
                                }
                            )
                        events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
                    elif body["model"].split("/")[-1] == "slow-stream":
                        events += [{"choices": [{"index": 0, "delta": {"content": f"{i} "}}]} for i in range(40)]
                        events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    else:
                        for word in f"echo: {text}".split(" "):
                            events.append({"choices": [{"index": 0, "delta": {"content": word + " "}}]})
                        events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    # As OpenAI: usage on one more chunk with no choices, only when the caller asks for it.
                    usage_events = [
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 11,
                                "completion_tokens": 7,
                                "total_tokens": 18,
                                "prompt_tokens_details": {"cached_tokens": 5},
                                "completion_tokens_details": {"reasoning_tokens": 3},
                            },
                        }
                    ]
                    if (body.get("stream_options") or {}).get("include_usage"):
                        events += usage_events
                    if body["model"].split("/")[-1] == "response-details":
                        events.insert(
                            0,
                            {
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"reasoning_content": "thinking", "refusal": "refused"},
                                        "logprobs": {"content": []},
                                    }
                                ]
                            },
                        )
                    payload = [
                        f"data: {json.dumps({'id': 'chatcmpl-1', 'model': body['model'], **e})}\n\n" for e in events
                    ] + ["data: [DONE]\n\n"]
                    return self._sse(payload, 0.2 if body["model"].split("/")[-1] == "slow-stream" else 0.0)
                message: dict[str, Any] = {"role": "assistant", "content": None if call else f"echo: {text}"}
                if body["model"].split("/")[-1] == "response-details":
                    message.update(refusal="refused", reasoning_content="thinking")
                if call:
                    message["tool_calls"] = [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": body["tools"][0]["function"]["name"],
                                "arguments": json.dumps({"query": text}),
                            },
                        }
                    ]
                return self._json(
                    200,
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": "tool_calls" if call else "stop",
                                "logprobs": {"content": []},
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 11,
                            "completion_tokens": 7,
                            "total_tokens": 18,
                            "prompt_tokens_details": {"cached_tokens": 5},
                            "completion_tokens_details": {"reasoning_tokens": 3},
                        },
                    },
                )

            def _anthropic(self, body: dict[str, Any]) -> None:
                messages = body.get("messages", [])
                text = _last_text(messages)
                last_is_result = messages and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in (messages[-1].get("content") or [])
                )
                call = body.get("tools") and not last_is_result
                thinking = (body.get("thinking") or {}).get("type") == "enabled"
                if thinking and last_is_result:
                    # As Anthropic: with thinking on, the tool-use turn must carry its thinking block, unchanged.
                    sent = [
                        b
                        for m in messages
                        if m.get("role") == "assistant"
                        for b in m.get("content") or []
                        if isinstance(b, dict) and b.get("type") == "thinking"
                    ]
                    if sent != [THINKING_BLOCK]:
                        return self._json(
                            400,
                            {
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "message": f"thinking block changed: {sent}",
                                },
                            },
                        )
                if body.get("stream"):
                    ev = [
                        (
                            "message_start",
                            {
                                "type": "message_start",
                                "message": {
                                    "id": "msg_1",
                                    "model": body["model"],
                                    "usage": {"input_tokens": 11, "output_tokens": 1},
                                },
                            },
                        )
                    ]
                    first = 0
                    if call and thinking:  # a thinking block first: two fragments, then the signature alone
                        first = 1
                        ev.append(
                            (
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": 0,
                                    "content_block": {"type": "thinking", "thinking": ""},
                                },
                            )
                        )
                        half = len(THINKING_BLOCK["thinking"]) // 2
                        for piece in (THINKING_BLOCK["thinking"][:half], THINKING_BLOCK["thinking"][half:]):
                            ev.append(
                                (
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": 0,
                                        "delta": {"type": "thinking_delta", "thinking": piece},
                                    },
                                )
                            )
                        ev.append(
                            (
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": 0,
                                    "delta": {"type": "signature_delta", "signature": THINKING_BLOCK["signature"]},
                                },
                            )
                        )
                        ev.append(("content_block_stop", {"type": "content_block_stop", "index": 0}))
                    if call:
                        args = json.dumps({"query": text})
                        ev.append(
                            (
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": first,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": "toolu_1",
                                        "name": body["tools"][0]["name"],
                                        "input": {},
                                    },
                                },
                            )
                        )
                        for i in range(0, len(args), 7):
                            ev.append(
                                (
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": first,
                                        "delta": {"type": "input_json_delta", "partial_json": args[i : i + 7]},
                                    },
                                )
                            )
                        stop = "tool_use"
                    else:
                        ev.append(
                            (
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": 0,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            )
                        )
                        for word in f"echo: {text}".split(" "):
                            ev.append(
                                (
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": 0,
                                        "delta": {"type": "text_delta", "text": word + " "},
                                    },
                                )
                            )
                        stop = "end_turn"
                    ev.append(("content_block_stop", {"type": "content_block_stop", "index": first}))
                    ev.append(
                        (
                            "message_delta",
                            {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 7}},
                        )
                    )
                    ev.append(("message_stop", {"type": "message_stop"}))
                    if body["model"].split("/")[-1] in ("truncated-stream", "truncated-done", "truncated-usage"):
                        ev = [(n, d) for n, d in ev if n != "message_delta"]
                        if body["model"].endswith("truncated-usage"):
                            ev.insert(-1, ("message_delta", {"type": "message_delta", "usage": {"output_tokens": 7}}))
                        if body["model"].endswith("truncated-stream"):
                            ev = [(n, d) for n, d in ev if n != "message_stop"]
                    return self._sse([f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in ev])
                content: list[dict[str, Any]]
                if call:
                    content = [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": body["tools"][0]["name"],
                            "input": {"query": text},
                        }
                    ]
                else:
                    content = [{"type": "text", "text": f"echo: {text}"}]
                return self._json(
                    200,
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": body["model"],
                        "content": content,
                        "stop_reason": "tool_use" if call else "end_turn",
                        "usage": {"input_tokens": 11, "output_tokens": 7},
                    },
                )

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
