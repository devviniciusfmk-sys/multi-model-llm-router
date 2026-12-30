# Multi-Model LLM Router

[![CI](https://github.com/devviniciusfmk-sys/multi-model-llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/devviniciusfmk-sys/multi-model-llm-router/actions/workflows/ci.yml)

One OpenAI-compatible endpoint that picks a model for each request. It guesses the kind of task from the prompt, sends it to the models set for that task, and tries the next one when a call fails.

> **Note:** a small reference build. The default config lists only free OpenRouter models (each id ends in `:free`), so `model: "auto"` never selects a paid model. You can add other OpenAI-compatible providers in [`config/routers.yaml`](config/routers.yaml).

## How it works

```
Client (OpenAI-compatible) → Router API → classify task → pick model
                                │
                                ├── task rules: code / writing / reasoning / bulk
                                ├── cooldown per provider/model pair
                                └── fallback chain: the order set in the YAML
```

- **Task classification** — keyword + heuristic rules decide the tier (reasoning, code, writing, bulk).
- **Model health** — a failed provider/model pair moves to the end of the automatic fallback chain. Repeated failures extend its cooldown. Other models on the same provider keep their own health state.
- **Fallback chain** — with `model: "auto"`, up to 3 candidates are tried in order. If all of them fail, the client gets an error.
- **Cost** — controlled only by which models you list for each tier. The router does not measure or limit spending.

## Stack

Python · FastAPI · httpx · Pydantic · pytest

## Run locally

Requires Python 3.11 or newer.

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

`model: "auto"` triggers routing; an explicit name such as `openrouter/google/gemma-4-31b-it:free` goes to that model, with no fallback.

## Status

Cooldown lives in memory and only for models named in the config. `GET /health` lists observed provider/model pairs under `providers`. Requests with `stream: true` receive HTTP 400 before any upstream call. Omit `stream`, send `false`, or send `null` for a JSON completion. A body that is not a JSON object receives HTTP 400. If the final attempt times out, the router returns HTTP 504.

### Limits

- A request body can be up to 10 MiB (10,485,760 bytes), enough for a photo sent as base64.
- A request can hold up to 100,000 lists and objects in total. Brackets inside text, such as pasted code, do not count.
- Objects and lists can be nested up to 100 levels, in requests and in provider replies.
- The body must be UTF-8. `NaN`, `Infinity`, numbers too large to represent (such as `1e999`) and unpaired surrogates (such as `\ud800`) are not accepted.

A request outside these limits receives HTTP 400. Provider replies follow the nesting and value rules, but not the size or count limits. A reply that breaks those rules, or that is not a completion, counts as a failed call, so `model: "auto"` tries the next model. An explicit model name receives HTTP 502.

A completion has a non-empty `choices` list, no `error` on the reply or on any choice, and in every choice a `message` object with `role` set to `assistant` and at least one of: text in `content` (a string, even an empty one, or a list of parts that includes a text part), a `refusal`, `tool_calls`, or `function_call`. There is one exception: null `content` with `finish_reason` `length` (token limit reached) or `content_filter` (text withheld) is passed on unchanged with HTTP 200, and `model: "auto"` does not call another model. A field with the wrong type, such as a numeric `content` or a tool call without a name and string input, makes the whole reply invalid.

## Local tests

The endpoint tests start a fake HTTP provider on loopback and use a dummy key. To run the suite:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

To run the API against a local OpenAI-compatible provider, set `ROUTER_CONFIG` to the path of a YAML file using the same structure as `config/routers.yaml`. Set its provider's `base_url` to your local server's API base and supply a dummy value for its `api_key_env` variable before starting Uvicorn.
