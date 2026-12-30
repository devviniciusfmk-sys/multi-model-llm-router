"""The shipped catalog must keep automatic routing on free model ids."""
from pathlib import Path

from app.config import load_config
from app.router import Router

PAID_MARKERS = ("claude", "gpt-4", "llama-3.1-70b", "deepseek")


def test_readme_auto_example_lands_on_a_free_model():
    readme = Path("README.md").read_text()
    note = readme.split("## How it works", 1)[0].lower()
    for marker in PAID_MARKERS:
        assert marker not in note
    assert '"model": "auto"' in readme
    config = load_config("config/routers.yaml")
    for provider in config.providers.values():
        assert provider.models
        assert all(model.endswith(":free") for model in provider.models)
    for rule in config.rules:
        for candidate in rule.candidates:
            model = candidate.split("/", 1)[1]
            assert model.endswith(":free")
            assert model in config.providers["openrouter"].models
    decision = Router(config).resolve("Refactor this SQL...")
    assert decision.tier == "code"
    assert decision.candidates[0].endswith(":free")
    assert all(marker not in decision.candidates[0] for marker in PAID_MARKERS)
