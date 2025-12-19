import os
from typing import Dict, Optional, Tuple


def get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v


def get_openai_client_config() -> Tuple[str, str, Dict[str, str]]:
    """Return (base_url, api_key, default_headers) for OpenAI SDK.

    Supports:
    - Direct Groq OpenAI-compatible endpoint
    - Helicone AI Gateway (OpenAI-compatible)
    - Helicone Gateway with Helicone-Target-Url header
    """

    provider = (get_env("LLM_PROVIDER", "groq") or "groq").lower()

    if provider == "groq":
        base_url = get_env("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        api_key = get_env("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY")
        return base_url, api_key, {}

    if provider == "helicone":
        helicone_base = get_env("HELICONE_BASE_URL")
        helicone_gateway_base = get_env("HELICONE_GATEWAY_BASE_URL")
        helicone_key = get_env("HELICONE_API_KEY")
        if not helicone_key:
            raise RuntimeError("Missing HELICONE_API_KEY")

        if helicone_base:
            # Helicone AI Gateway: pass Helicone key as Authorization Bearer.
            return helicone_base, helicone_key, {}

        # Helicone Gateway (header-based routing)
        base_url = helicone_gateway_base or "https://gateway.helicone.ai/v1"
        target_url = get_env("HELICONE_TARGET_URL", "https://api.groq.com")

        headers = {
            "Helicone-Auth": f"Bearer {helicone_key}",
            "Helicone-Target-Url": target_url,
            "Helicone-Target-Provider": "Groq",
        }

        # You still must provide the upstream provider auth (Groq) as Authorization.
        groq_key = get_env("GROQ_API_KEY")
        if not groq_key:
            raise RuntimeError("Missing GROQ_API_KEY (required when routing to Groq through Helicone gateway)")

        return base_url, groq_key, headers

    raise RuntimeError(f"Unknown LLM_PROVIDER: {provider}")


def get_model_name() -> str:
    return get_env("GROQ_MODEL", "moonshotai/kimi-k2-instruct-0905")
