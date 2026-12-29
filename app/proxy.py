"""OpenAI-compatible passthrough to the chosen provider."""
from __future__ import annotations

import json
import os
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


def prepare_payload(raw: bytes) -> dict:
    """Turn the raw body into a chat payload, or raise ClientError.

    ``stream: null`` is the same as leaving stream out. Any other value
    except false is refused, because this router only returns one JSON body.
    """
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ClientError("Request body must be a JSON object.") from exc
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
    data = resp.json()
    data["_meta"] = {"provider": provider_cfg.name, "model": model, "latency_ms": round(latency_ms, 1)}
    return data
