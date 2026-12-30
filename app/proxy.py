"""OpenAI-compatible passthrough to the chosen provider."""
from __future__ import annotations

import json
import os
import re
import time

import httpx

from .config import RouterConfig


class ProviderError(Exception):
    def __init__(self, provider: str, status: int, detail: str) -> None:
        self.provider = provider
        self.status = status
        super().__init__(f"{provider} returned {status}: {detail}")


class ClientError(Exception):
    """The caller sent a body this router will not forward."""

    def __init__(self, detail: str, status: int = 400) -> None:
        self.status = status
        self.detail = detail
        super().__init__(detail)


# Room for a photo sent as base64, and for nested tool schemas.
MAX_BODY_BYTES = 10 * 1_048_576
MAX_JSON_DEPTH = 100
# Far above real chats and tool schemas. Millions of tiny lists fit in the byte
# limit and would stall the server while they are parsed.
MAX_REQUEST_CONTAINERS = 100_000

# A JSON string, closed or not. The possessive repeats never backtrack.
_JSON_STRING = re.compile(rb'"[^"\\]*+(?:\\.[^"\\]*+)*+"?', re.DOTALL)


def _too_many_containers(raw: bytes, limit: int = MAX_REQUEST_CONTAINERS) -> bool:
    """Count lists and objects without parsing. Brackets inside text do not count."""
    if raw.count(b"[") + raw.count(b"{") <= limit:
        return False
    outside = _JSON_STRING.sub(b"", raw)
    return outside.count(b"[") + outside.count(b"{") > limit


def _nested_too_deep(value: object, limit: int = MAX_JSON_DEPTH) -> bool:
    pending = [(value, 1)]
    while pending:
        node, depth = pending.pop()
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if depth > limit:
            return True
        pending.extend((child, depth + 1) for child in children if isinstance(child, dict | list))
    return False


def _is_named_call(call: object, input_key: str = "arguments") -> bool:
    return (
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and bool(call["name"])
        and isinstance(call.get(input_key), str)
    )


def _is_tool_call(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") == "custom":
        return _is_named_call(item.get("custom"), "input")
    return _is_named_call(item.get("function"))


def _is_content_part(part: object) -> bool:
    if not isinstance(part, dict) or not isinstance(part.get("type"), str):
        return False
    return part["type"] != "text" or isinstance(part.get("text"), str)


# With these reasons a reply may rightly have no text, and the client needs to know why.
_NO_TEXT_REASONS = ("length", "content_filter")


def _is_reply_message(message: object, finish_reason: object = None) -> bool:
    """An assistant message with nothing malformed, and something to hand back.

    That is text, a refusal or a tool call, or null content that the finish
    reason explains.
    """
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    content = message.get("content")
    refusal = message.get("refusal")
    tool_calls = message.get("tool_calls")
    function_call = message.get("function_call")

    has_text = isinstance(content, str)
    if isinstance(content, list):
        if not all(_is_content_part(part) for part in content):
            return False
        has_text = any(part["type"] == "text" for part in content)
    elif content is not None and not has_text:
        return False
    if refusal is not None and not isinstance(refusal, str):
        return False
    if tool_calls is not None and not (
        isinstance(tool_calls, list) and all(_is_tool_call(item) for item in tool_calls)
    ):
        return False
    if function_call is not None and not _is_named_call(function_call):
        return False
    if has_text or refusal or tool_calls or function_call is not None:
        return True
    return content is None and finish_reason in _NO_TEXT_REASONS


def _is_completion(data: object) -> bool:
    """A chat reply has choices that each carry a usable message, and no error.

    An empty object, ``choices: null`` and ``choices: []`` are not completions.
    """
    if not isinstance(data, dict) or data.get("error"):
        return False
    choices = data.get("choices")
    return (
        isinstance(choices, list)
        and len(choices) > 0
        and all(
            isinstance(item, dict)
            and not item.get("error")
            and _is_reply_message(item.get("message"), item.get("finish_reason"))
            for item in choices
        )
    )


def _load_sendable_json(text: str) -> object:
    """Parse JSON that this router can also write out again.

    Python's parser accepts NaN, Infinity, numbers such as 1e999 and half of a
    surrogate pair, none of which can be sent on. Raises ValueError for those
    and for invalid JSON, and RecursionError for JSON nested past the limit.
    """
    value = json.loads(text)
    if _nested_too_deep(value):
        raise RecursionError("JSON is nested too deeply")
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return value


def prepare_payload(raw: bytes) -> dict:
    """Turn the raw body into a chat payload, or raise ClientError.

    ``stream: null`` is the same as leaving stream out. Any other value
    except false is refused, because this router only returns one JSON body.
    Bytes that are not UTF-8, values that cannot be sent on, and JSON that is
    too large or too deep, are a client error rather than a server failure.
    """
    if len(raw) > MAX_BODY_BYTES:
        raise ClientError(f"Request body is too large (limit: {MAX_BODY_BYTES} bytes).")
    if _too_many_containers(raw):
        raise ClientError(
            f"Request JSON has too many lists and objects (limit: {MAX_REQUEST_CONTAINERS})."
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ClientError("Request body must be UTF-8 JSON.") from exc
    try:
        payload = _load_sendable_json(text)
    except RecursionError as exc:
        raise ClientError(
            f"Request JSON is nested too deeply (limit: {MAX_JSON_DEPTH} levels)."
        ) from exc
    except ValueError as exc:
        raise ClientError("Request body must be a valid JSON object.") from exc
    if not isinstance(payload, dict):
        raise ClientError("Request body must be a JSON object.")
    if "messages" in payload:
        messages = payload["messages"]
        if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
            raise ClientError("messages must be a list of objects.")
    if payload.get("stream") is None:
        payload.pop("stream", None)
    elif payload["stream"] is not False:
        raise ClientError("Streaming is unsupported. Set stream to false.")
    return payload


def tracks_cooldown(candidate: str, config: RouterConfig) -> bool:
    """Keep cooldown memory only for models the config already names.

    An explicit call to an unknown model still goes through, but storing
    each new name would grow without a limit.
    """
    if any(candidate in rule.candidates for rule in config.rules):
        return True
    provider_name, sep, model = candidate.partition("/")
    if not sep:
        return False
    provider = config.providers.get(provider_name)
    return bool(provider and model in provider.models)


def api_key_for(provider_cfg) -> str:
    key = os.environ.get(provider_cfg.api_key_env, "")
    if not key:
        raise ProviderError(provider_cfg.name, 401, f"missing env {provider_cfg.api_key_env}")
    return key


async def forward(provider_cfg, model: str, payload: dict) -> dict:
    """Forward a chat-completions payload; raises ProviderError on failure."""
    url = f"{provider_cfg.base_url.rstrip('/')}/chat/completions"
    body = {**payload, "model": model}
    headers = {"Authorization": f"Bearer {api_key_for(provider_cfg)}"}
    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=provider_cfg.timeout_s) as client:
            resp = await client.post(url, json=body, headers=headers)
    except httpx.TimeoutException as exc:
        raise ProviderError(provider_cfg.name, 504, "upstream timed out") from exc
    except httpx.RequestError as exc:
        raise ProviderError(provider_cfg.name, 502, "upstream connection failed") from exc
    latency_ms = (time.monotonic() - start) * 1000
    if resp.status_code >= 400:
        raise ProviderError(provider_cfg.name, resp.status_code, resp.text[:300])
    try:
        data = _load_sendable_json(resp.content.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ProviderError(provider_cfg.name, 502, "upstream returned invalid JSON") from exc
    # A 200 that cannot be handed to the client did not succeed.
    # ``error: null`` next to a real choice stays a success.
    if not _is_completion(data):
        detail = data.get("error") if isinstance(data, dict) and data.get("error") else (
            "upstream returned no completion"
        )
        raise ProviderError(provider_cfg.name, 502, str(detail)[:300])
    data["_meta"] = {"provider": provider_cfg.name, "model": model, "latency_ms": round(latency_ms, 1)}
    return data
