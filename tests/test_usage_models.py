import pytest

from llm_query_utils.usage_models import MODEL_ALIASES, model_identity


@pytest.mark.parametrize("original,canonical,provider", [
    ("openai-codex/gpt-6.1-sol", "gpt-6.1-sol", "openai-codex"),
    ("openai-codex/gpt-6-sol", "gpt-6-sol", "openai-codex"),
    ("claude-bridge/claude-opus-5-5", "claude-opus-5-5", "claude-bridge"),
    ("claude-bridge/claude-fable-5-1", "claude-fable-5-1", "claude-bridge"),
    ("claude-code/claude-opus-5-5", "claude-opus-5-5", "claude-code"),
    ("claude-code/claude-haiku-5-5", "claude-haiku-5-5", "claude-code"),
    ("claude-code/", "claude-code/", None),
    ("anthropic/claude-opus-5-5", "claude-opus-5-5", "anthropic"),
    ("other/claude-opus-5-5", "other/claude-opus-5-5", None),
    ("claude-opus-5-5", "claude-opus-5-5", None),
    ("gpt-6.1-sol", "gpt-6.1-sol", None),
    ("gpt-5.6-sol", "gpt-5.6-sol", None),
    ("gpt-6-luna", "gpt-6-luna", None),
    ("other/gpt-6.1-sol", "other/gpt-6.1-sol", None),
    ("openai-codex/unknown", "openai-codex/unknown", None),
    ("", "", None),
    (None, None, None),
])
def test_only_explicit_aliases_are_normalized(original, canonical, provider):
    assert model_identity(original) == (canonical, provider)


def test_aliases_are_idempotent():
    for original in [*MODEL_ALIASES, "claude-code/claude-opus-5-5", "claude-bridge/claude-sonnet-5-5", "anthropic/claude-fable-5-2"]:
        canonical = model_identity(original)[0]
        assert model_identity(canonical) == (canonical, None)
