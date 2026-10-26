import pytest

from llm_query_utils.usage_models import MODEL_ALIASES, model_identity


@pytest.mark.parametrize("original,canonical,provider", [
    ("openai-codex/gpt-6.1-sol", "gpt-6.1-sol", "openai-codex"),
    ("openai-codex/gpt-6-sol", "gpt-6-sol", "openai-codex"),
    ("claude-bridge/claude-opus-5-5", "claude-opus-5-5", "claude-bridge"),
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
    for original, (canonical, _) in MODEL_ALIASES.items():
        assert model_identity(canonical) == (canonical, None)
        assert model_identity(original)[0] == canonical
