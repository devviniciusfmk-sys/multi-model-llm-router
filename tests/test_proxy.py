import pytest

from app.config import ProviderConfig, RouterConfig, RoutingRule
from app.proxy import ClientError, ProviderError, api_key_for, prepare_payload, tracks_cooldown


def test_missing_api_key_raises():
    cfg = ProviderConfig(name="x", base_url="https://x", api_key_env="DEFINITELY_NOT_SET_12345")
    with pytest.raises(ProviderError):
        api_key_for(cfg)


def test_provider_error_message(monkeypatch):
    cfg = ProviderConfig(name="x", base_url="https://x", api_key_env="MY_KEY_XYZ")
    monkeypatch.setenv("MY_KEY_XYZ", "sk-test")
    assert api_key_for(cfg) == "sk-test"


def test_null_stream_is_omitted():
    payload = prepare_payload(b'{"model":"auto","stream":null}')
    assert payload == {"model": "auto"}


def test_false_stream_is_kept():
    payload = prepare_payload(b'{"model":"auto","stream":false}')
    assert payload["stream"] is False


def test_stream_true_is_client_error():
    with pytest.raises(ClientError) as caught:
        prepare_payload(b'{"stream":true}')
    assert caught.value.status == 400


@pytest.mark.parametrize("raw", [b"{oops", b"[1,2]", b'{"model":"auto","messages":null}', b'{"messages":[1]}'])
def test_invalid_body_is_client_error(raw):
    with pytest.raises(ClientError) as caught:
        prepare_payload(raw)
    assert caught.value.status == 400


def test_invented_model_is_not_tracked():
    provider = ProviderConfig(
        name="local", base_url="http://127.0.0.1", api_key_env="X", models=["known"]
    )
    config = RouterConfig(
        providers={"local": provider},
        rules=[RoutingRule(tier="writing", candidates=["local/known"])],
    )
    assert tracks_cooldown("local/known", config)
    assert not tracks_cooldown("local/invented", config)
