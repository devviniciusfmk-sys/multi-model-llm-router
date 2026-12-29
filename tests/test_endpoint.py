import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from app import main
from app.config import ProviderConfig, RouterConfig, RoutingRule
from app.health import HealthRegistry
from app.router import Router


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
            status = {"lab/busy": 429, "lab/missing": 404}.get(model, 200)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"model": model}).encode())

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
        response = await client.post("/v1/chat/completions", json={"model": "auto"})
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
        content=b'{"model":"auto","stream":null}',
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
