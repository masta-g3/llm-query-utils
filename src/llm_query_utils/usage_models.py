"""Explicit reporting aliases, independent of query routing and pricing."""

# Unknown providers and model IDs retain their exact identity.
MODEL_ALIASES = {
    "openai-codex/gpt-6.1-sol": ("gpt-6.1-sol", "openai-codex"),
    "openai-codex/gpt-6-sol": ("gpt-6-sol", "openai-codex"),
    "claude-bridge/claude-opus-5-5": ("claude-opus-5-5", "claude-bridge"),
}


def model_identity(model: str | None) -> tuple[str | None, str | None]:
    """Return the canonical model and recorded provider; never infer a provider."""
    return MODEL_ALIASES.get(model, (model, None))
