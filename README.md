# Multi-Model LLM Router

[![CI](https://github.com/devviniciusfmk-sys/multi-model-llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/devviniciusfmk-sys/multi-model-llm-router/actions/workflows/ci.yml)

One OpenAI-compatible endpoint that picks a model for each request. It guesses the kind of task from the prompt, sends it to the models set for that task, and tries the next one when a call fails.

> **Note:** a small reference build. The default config reaches Claude, GPT, Llama and DeepSeek models through one provider, OpenRouter. You can add other OpenAI-compatible providers in [`config/routers.yaml`](config/routers.yaml).

## How it works

```
Client (OpenAI-compatible) → Router API → classify task → pick model
                                │
                                ├── task rules: code / writing / reasoning / bulk
                                ├── health check per provider (cooldown on 429/5xx)
                                └── fallback chain: the order set in the YAML
```

- **Task classification** — keyword + heuristic rules decide the tier (reasoning, code, writing, bulk).
- **Provider health** — a provider that fails goes into cooldown, longer after each failure in a row. While it cools down it is tried last.
- **Fallback chain** — with `model: "auto"`, up to 3 candidates are tried in order. If all of them fail, the client gets an error.
- **Cost** — controlled only by which models you list for each tier. The router does not measure or limit spending.

## Stack

Python · FastAPI · httpx · Pydantic · pytest

## Run locally

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your-key   # or any OpenAI-compatible endpoints
uvicorn app.main:app --reload --port 3000
```

```bash
curl http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Refactor this SQL..."}]}'
```

`model: "auto"` triggers routing; an explicit name such as `openrouter/openai/gpt-4o-mini` goes to that model, with no fallback.

## Status

The routing core, cooldown and fallback order work and have 16 unit tests. Cooldown is per provider, not per model, and lives in memory. Streaming responses are not supported.
