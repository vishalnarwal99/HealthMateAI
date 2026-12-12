from utils.llm_provider import (
    LLMConfig,
    PROVIDER_META,
    ProviderError,
    detect_default_config,
    generate_text,
    get_active_config,
    get_runtime_mode,
    is_demo_mode,
    list_ollama_models,
    pop_fallback_notice,
    set_active_config,
    test_connection,
)


def generate(prompt: str) -> str:
    """Backwards-compatible entry point used by all agents and main.py."""
    return generate_text(prompt)


__all__ = [
    "LLMConfig",
    "PROVIDER_META",
    "ProviderError",
    "detect_default_config",
    "generate",
    "generate_text",
    "get_active_config",
    "get_runtime_mode",
    "is_demo_mode",
    "list_ollama_models",
    "pop_fallback_notice",
    "set_active_config",
    "test_connection",
]
