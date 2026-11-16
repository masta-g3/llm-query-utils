"""Explicit reporting aliases, independent of query routing and pricing."""

# Unknown providers and model IDs retain their exact identity.
MODEL_ALIASES = {
    "openai-codex/gpt-6.1-sol": ("gpt-6.1-sol", "openai-codex"),
    "openai-codex/gpt-6-sol": ("gpt-6-sol", "openai-codex"),
}

# Routes to Anthropic models (subscription and direct API): every model under these
# Pi providers reports as the bare Anthropic model ID, with the route kept in `provider`.
ANTHROPIC_ROUTE_PROVIDERS = ("claude-code", "claude-bridge", "anthropic")


def model_identity(model: str | None) -> tuple[str | None, str | None]:
    """Return the canonical model and recorded provider; never infer a provider."""
    if model in MODEL_ALIASES:
        return MODEL_ALIASES[model]
    provider, _, model_id = (model or "").partition("/")
    if provider in ANTHROPIC_ROUTE_PROVIDERS and model_id:
        return model_id, provider
    return model, None
