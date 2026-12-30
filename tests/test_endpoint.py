import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from app import main
from app.config import ProviderConfig, RouterConfig, RoutingRule
from app.health import HealthRegistry
from app.router import Router


def _reply(**message) -> dict:
    return {"message": {"role": "assistant", **message}}


_CALL = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}

BAD_CHOICES = {
    "lab/nomessage": {},
    "lab/msglist": {"message": ["sample"]},
    "lab/number": _reply(content=37),
    "lab/roleonly": _reply(),
    "lab/nullcontent": _reply(content=None, tool_calls=[]),
    "lab/badparts": _reply(content=["sample"]),
    "lab/notextparts": _reply(content=[]),
    "lab/badtool": _reply(content=None, tool_calls=[{}]),
    "lab/badargs": _reply(tool_calls=[{"function": {"name": "f", "arguments": 1}}]),
    "lab/badfcall": _reply(function_call={"name": ""}),
    "lab/choiceerr": {**_reply(content=""), "error": {"message": "upstream broke"}},
    "lab/stopnull": {**_reply(content=None), "finish_reason": "stop"},
    "lab/userrole": {"message": {"role": "user", "content": "ok"}},
    "lab/norole": {"message": {"content": "ok"}},
    "lab/userlength": {"message": {"role": "user", "content": None}, "finish_reason": "length"},
    "lab/emptypartslength": {**_reply(content=[]), "finish_reason": "length"},
}

GOOD_CHOICES = {
    "lab/blanktext": _reply(content=""),
    "lab/parts": _reply(content=[{"type": "text", "text": "ok"}]),
    "lab/tool": _reply(content=None, tool_calls=[_CALL]),
    "lab/toolonly": _reply(tool_calls=[_CALL]),
    "lab/customtool": _reply(
        tool_calls=[{"id": "c", "type": "custom", "custom": {"name": "f", "input": "x"}}]
    ),
    "lab/fcall": _reply(content=None, function_call={"name": "f", "arguments": "{}"}),
    "lab/refusal": _reply(content=None, refusal="I cannot help with that."),
    "lab/length": {**_reply(content=None), "finish_reason": "length"},
    "lab/filtered": {**_reply(content=None), "finish_reason": "content_filter"},
    "lab/blanklength": {**_reply(content=""), "finish_reason": "length"},
}


@pytest.fixture
def upstream():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            calls.append(model)
            if model == "lab/slow":
                threading.Event().wait(0.5)
                return
            odd = {
                "lab/html": (b"<html>nope</html>", "text/html"),
                "lab/plain": (b"ok", "text/plain"),
                "lab/null": (b"null", "application/json"),
                "lab/num": (b"4", "application/json"),
                "lab/cut": (b'{"choices":', "application/json"),
                "lab/err": (
                    json.dumps({"choices": None, "error": {"message": "bad"}}).encode(),
                    "application/json",
                ),
                "lab/blank": (
                    json.dumps({
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "error": None,
                    }).encode(),
                    "application/json",
                ),
                "lab/obj": (b"{}", "application/json"),
                "lab/nullchoices": (b'{"choices":null}', "application/json"),
                "lab/emptychoices": (b'{"choices":[]}', "application/json"),
                "lab/inf": (_reply_with_score(b"Infinity"), "application/json"),
                "lab/depth100": (_reply_at_depth(100), "application/json"),
                "lab/depth101": (_reply_at_depth(101), "application/json"),
                "lab/empty": (b"", "application/json"),
                "lab/list": (b'[{"model":"lab/list"}]', "application/json"),
                "lab/latin1": (
                    b'{"choices":[{"message":{"role":"assistant","content":"a\xe7"}}]}',
                    "application/json",
                ),
                "lab/deep": (
                    b'{"choices":' + b"[" * 100_000 + b"]" * 100_000 + b"}",
                    "application/json",
                ),
                "lab/nested": (
                    b'{"choices":' + b"[" * 200 + b"]" * 200 + b"}",
                    "application/json",
                ),
                "lab/nan": (_reply_with_score(b"NaN"), "application/json"),
                "lab/huge": (_reply_with_score(b"1e999"), "application/json"),
                "lab/half": (
                    b'{"choices":[{"message":{"role":"assistant","content":"\\ud800"}}]}',
                    "application/json",
                ),
                "lab/erronly": (
                    json.dumps({"error": {"message": "nope"}}).encode(),
                    "application/json",
                ),
            }
            odd.update({
                name: (json.dumps({"choices": [choice]}).encode(), "application/json")
                for name, choice in {**BAD_CHOICES, **GOOD_CHOICES}.items()
            })
            if model in odd:
                body, content_type = odd[model]
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            status = {"lab/busy": 429, "lab/missing": 404}.get(model, 200)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "model": model,
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            }).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield server.server_port, calls
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
async def client(upstream, monkeypatch):
    port, _ = upstream
    provider = ProviderConfig(name="local", base_url=f"http://127.0.0.1:{port}/v1",
                              api_key_env="TEST_ROUTER_KEY", timeout_s=0.2)
    config = RouterConfig(providers={"local": provider}, rules=[
        RoutingRule(tier="writing", candidates=["local/lab/busy", "local/lab/ready"]),
    ])
    health = HealthRegistry()
    monkeypatch.setenv("TEST_ROUTER_KEY", "local-fixture")
    monkeypatch.setattr(main, "config", config)
    monkeypatch.setattr(main, "health", health)
    monkeypatch.setattr(main, "router", Router(config, health))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                 base_url="http://router") as api:
        yield api


async def test_same_provider_sibling_remains_available(client, upstream):
    for _ in range(2):
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert response.json()["_meta"]["model"] == "lab/ready"
    assert upstream[1] == ["lab/busy", "lab/ready", "lab/ready"]


async def test_stream_rejected_before_contacting_provider(client, upstream):
    response = await client.post("/v1/chat/completions", json={"stream": True})
    assert response.status_code == 400
    assert "stream" in response.json()["error"].lower()
    assert upstream[1] == []


async def test_null_stream_reaches_provider(client, upstream):
    response = await client.post(
        "/v1/chat/completions",
        content=b'{"model":"auto","stream":null,"messages":[{"role":"user","content":"hi"}]}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 200
    assert upstream[1] == ["lab/busy", "lab/ready"]


@pytest.mark.parametrize("body", [b"{oops", b"[1,2]", b'{"model":"auto","messages":null}'])
async def test_invalid_body_is_client_error(client, upstream, body):
    response = await client.post(
        "/v1/chat/completions",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
    assert upstream[1] == []


async def test_invented_models_do_not_grow_health(client):
    for name in ("local/invented-a", "local/invented-b"):
        response = await client.post("/v1/chat/completions", json={"model": name})
        assert response.status_code == 200
    listed = (await client.get("/health")).json()["providers"]
    assert "local/invented-a" not in listed
    assert "local/invented-b" not in listed


@pytest.mark.parametrize(("model", "status"), [
    ("missing", 400), ("local/lab/missing", 404), ("local/lab/slow", 504),
])
async def test_model_errors(client, model, status):
    response = await client.post("/v1/chat/completions", json={"model": model})
    assert response.status_code == status


async def test_multipart_auto_does_not_crash(client, upstream):
    response = await client.post("/v1/chat/completions", json={
        "model": "auto",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hello there"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaaa"}},
        ]}],
    })
    assert response.status_code == 200
    assert response.json()["_meta"]["model"] == "lab/ready"


@pytest.mark.parametrize("content", [1, True])
async def test_non_text_content_with_auto_does_not_crash(client, content):
    response = await client.post("/v1/chat/completions", json={
        "model": "auto",
        "messages": [{"role": "user", "content": content}],
    })
    assert response.status_code == 200


def _route(monkeypatch, health, *models: str) -> None:
    port_provider = main.config.providers["local"]
    config = RouterConfig(
        providers={"local": port_provider},
        rules=[RoutingRule(tier="writing", candidates=[f"local/{name}" for name in models])],
    )
    monkeypatch.setattr(main, "config", config)
    monkeypatch.setattr(main, "health", health)
    monkeypatch.setattr(main, "router", Router(config, health))


@pytest.mark.parametrize("bad", [
    "lab/html", "lab/plain", "lab/null", "lab/num", "lab/cut", "lab/empty", "lab/list",
    "lab/latin1", "lab/deep", "lab/nested", "lab/nan", "lab/huge", "lab/half",
    "lab/obj", "lab/nullchoices", "lab/emptychoices", "lab/inf", *BAD_CHOICES,
])
async def test_non_json_success_uses_fallback(client, upstream, monkeypatch, bad):
    health = HealthRegistry()
    _route(monkeypatch, health, bad, "lab/ready")
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["_meta"]["model"] == "lab/ready"
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    assert upstream[1] == [bad, "lab/ready"]
    assert health.get(f"local/{bad}").consecutive_failures == 1


async def test_error_field_on_success_uses_fallback(client, upstream, monkeypatch):
    health = HealthRegistry()
    _route(monkeypatch, health, "lab/err", "lab/ready")
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert upstream[1] == ["lab/err", "lab/ready"]
    assert health.get("local/lab/err").consecutive_failures == 1


async def test_error_object_without_choices_uses_fallback(client, upstream, monkeypatch):
    health = HealthRegistry()
    _route(monkeypatch, health, "lab/erronly", "lab/ready")
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert upstream[1] == ["lab/erronly", "lab/ready"]
    assert health.get("local/lab/erronly").consecutive_failures == 1


@pytest.mark.parametrize("body", [{"model": "auto"}, {"model": "auto", "messages": []}])
async def test_auto_without_messages_is_rejected(client, upstream, body):
    response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    assert upstream[1] == []


@pytest.mark.parametrize("bad", [
    "lab/obj", "lab/nullchoices", "lab/emptychoices", "lab/nan", "lab/inf",
    "lab/latin1", "lab/nested", "lab/huge", "lab/half", *BAD_CHOICES,
])
async def test_explicit_bad_reply_is_bad_gateway(client, upstream, bad):
    response = await client.post(
        "/v1/chat/completions",
        json={"model": f"local/{bad}", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 502
    assert response.status_code != 500
    assert upstream[1] == [bad]


async def test_valid_reply_formats_reach_the_client(client, upstream, monkeypatch):
    for requested in ("explicit", "auto"):
        for name, choice in GOOD_CHOICES.items():
            health = HealthRegistry()
            _route(monkeypatch, health, name, "lab/ready")
            upstream[1].clear()
            response = await client.post("/v1/chat/completions", json={
                "model": f"local/{name}" if requested == "explicit" else "auto",
                "messages": [{"role": "user", "content": "hi"}],
            })
            assert response.status_code == 200, (requested, name)
            assert response.json()["choices"] == [choice], (requested, name)
            assert upstream[1] == [name], (requested, name)
            assert health.get(f"local/{name}").consecutive_failures == 0


async def test_null_error_field_stays_success(client, upstream, monkeypatch):
    health = HealthRegistry()
    _route(monkeypatch, health, "lab/blank", "lab/ready")
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert upstream[1] == ["lab/blank"]
    assert health.get("local/lab/blank").consecutive_failures == 0


@pytest.mark.parametrize("value", [
    b"NaN", b"Infinity", b"-Infinity", b"1e999", b'"\\ud800"', b"9" * 5000,
], ids=["nan", "inf", "neg-inf", "overflow", "half-character", "huge-integer"])
@pytest.mark.parametrize("model", [b"auto", b"local/lab/ready"])
async def test_unsendable_value_is_client_error(client, upstream, model, value):
    body = (b'{"model":"' + model + b'","temperature":' + value
            + b',"messages":[{"role":"user","content":"hi"}]}')
    response = await client.post(
        "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert upstream[1] == []


async def test_photo_sized_request_is_accepted(client):
    image = "data:image/jpeg;base64," + "a" * 2_000_000
    response = await client.post("/v1/chat/completions", json={
        "model": "local/lab/ready",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
        ]}],
    })
    assert response.status_code == 200


async def test_nested_tool_schema_is_accepted(client):
    schema: dict = {"type": "string"}
    for _ in range(14):
        schema = {"type": "object", "properties": {"child": schema}}
    response = await client.post("/v1/chat/completions", json={
        "model": "local/lab/ready",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": schema}}],
    })
    assert response.status_code == 200


def _body_with_containers(total: int) -> bytes:
    # The body object, the messages list, one message and the "extra" list make four.
    extra = b",".join([b"[]"] * (total - 4))
    return (b'{"model":"local/lab/ready","messages":[{"role":"user","content":"hi"}],"extra":['
            + extra + b"]}")


async def _post_raw(client, body: bytes):
    return await client.post(
        "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
    )


async def test_request_at_the_container_limit_is_accepted(client):
    response = await _post_raw(client, _body_with_containers(100_000))
    assert response.status_code == 200


async def test_too_many_containers_is_rejected_before_parsing(client, upstream, monkeypatch):
    body = _body_with_containers(100_001)

    def no_parsing(*args, **kwargs):
        raise AssertionError("the body must be refused before it is parsed")

    with monkeypatch.context() as patch:
        patch.setattr("app.proxy.json.loads", no_parsing)
        response = await _post_raw(client, body)
    assert response.status_code == 400
    assert "100000" in response.json()["error"]
    assert upstream[1] == []


def _reply_at_depth(levels: int) -> bytes:
    nest = b'"x"'
    for _ in range(levels - 3):
        nest = b'{"a":' + nest + b"}"
    return (
        b'{"choices":[{"message":{"role":"assistant","content":"ok"},"extra":' + nest + b"}]}"
    )


def _reply_with_score(value: bytes) -> bytes:
    return (
        b'{"choices":[{"message":{"role":"assistant","content":"ok"},"score":' + value + b"}]}"
    )


def _request_at_depth(levels: int) -> bytes:
    inner = b'"x"'
    for _ in range(levels - 1):
        inner = b'{"a":' + inner + b"}"
    return (
        b'{"model":"local/lab/ready","messages":[{"role":"user","content":"hi"}],"extra":'
        + inner
        + b"}"
    )


@pytest.mark.parametrize(("levels", "status"), [(100, 200), (101, 400)])
async def test_request_depth_limit(client, upstream, levels, status):
    response = await _post_raw(client, _request_at_depth(levels))
    assert response.status_code == status
    if status == 400:
        assert upstream[1] == []


async def test_provider_reply_at_depth_limit_is_success(client, upstream, monkeypatch):
    health = HealthRegistry()
    _route(monkeypatch, health, "lab/depth100")
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert upstream[1] == ["lab/depth100"]
    assert health.get("local/lab/depth100").consecutive_failures == 0


async def test_provider_reply_past_depth_limit_tries_the_next(client, upstream, monkeypatch):
    health = HealthRegistry()
    _route(monkeypatch, health, "lab/depth101", "lab/ready")
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["_meta"]["model"] == "lab/ready"
    assert upstream[1] == ["lab/depth101", "lab/ready"]
    assert health.get("local/lab/depth101").consecutive_failures == 1


async def test_brackets_inside_text_do_not_count(client):
    code = 'say \\"[{\\" ' + "[{" * 100_000
    response = await _post_raw(
        client,
        ('{"model":"local/lab/ready","messages":[{"role":"user","content":"' + code + '"}]}')
        .encode(),
    )
    assert response.status_code == 200
