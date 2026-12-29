"""FastAPI entrypoint — OpenAI-compatible endpoint with routing."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .classifier import user_prompt
from .config import load_config
from .health import HealthRegistry
from .proxy import ClientError, ProviderError, forward, prepare_payload, tracks_cooldown
from .router import Router

app = FastAPI(title="multi-model-llm-router", version="0.1.0")
config = load_config()
health = HealthRegistry(cooldown_s=config.cooldown_s)
router = Router(config, health)


@app.get("/health")
async def health_check() -> dict:
    return {
        "status": "ok",
        "providers": {
            name: {
                "available": h.is_available(),
                "consecutive_failures": h.consecutive_failures,
                "last_latency_ms": h.last_latency_ms,
            }
            for name, h in health._health.items()
        },
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    try:
        payload = prepare_payload(await request.body())
    except ClientError as exc:
        return JSONResponse({"error": exc.detail}, status_code=exc.status)
    requested_model = payload.get("model", "auto")
    if requested_model != "auto":
        if not isinstance(requested_model, str):
            return JSONResponse({"error": "Expected model as provider/model or auto."}, status_code=400)
        provider, _, model = requested_model.partition("/")
        if not provider or not model:
            return JSONResponse({"error": "Expected model as provider/model or auto."}, status_code=400)
        if provider not in config.providers:
            return JSONResponse({"error": "Unknown provider."}, status_code=404)

    if requested_model == "auto" and not payload.get("messages"):
        return JSONResponse(
            {"error": "messages is required when model is auto."},
            status_code=400,
        )

    prompt = user_prompt(payload.get("messages"))

    decision = router.resolve(prompt, requested_model)
    if not decision.candidates:
        return JSONResponse({"error": f"no route for tier '{decision.tier}'"}, status_code=503)

    last_error: ProviderError | None = None
    for candidate in decision.candidates[: config.max_fallbacks]:
        provider_name, model = candidate.split("/", 1)
        provider_cfg = config.providers.get(provider_name)
        if provider_cfg is None:
            continue
        try:
            result = await forward(provider_cfg, model, payload)
            if tracks_cooldown(candidate, config):
                health.record_success(candidate, result["_meta"]["latency_ms"])
            return JSONResponse(result)
        except ProviderError as exc:
            if tracks_cooldown(candidate, config):
                health.record_failure(candidate)
            last_error = exc
            continue

    status = last_error.status if last_error else 503
    return JSONResponse(
        {"error": "all candidates failed", "last": str(last_error), "tier": decision.tier},
        status_code=status if status < 500 or status == 504 else 502,
    )
