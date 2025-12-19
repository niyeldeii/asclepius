import os
from typing import Optional, Dict

import dspy
from dspy.clients.openai import OpenAIProvider

from .llm_config import get_openai_client_config, get_model_name


def configure_dspy_lm(
    model: Optional[str] = None,
    temperature: Optional[float] = 0.1,
    max_tokens: Optional[int] = 1600,
) -> dspy.LM:
    """Configure DSPy to use an OpenAI-compatible backend.

    Works with:
    - Groq OpenAI-compatible endpoint
    - Helicone AI Gateway
    - Helicone Gateway with target headers routing to Groq

    Note: This sets a global LM via dspy.configure(lm=...).
    """

    base_url, api_key, headers = get_openai_client_config()
    model = model or get_model_name()

    provider = OpenAIProvider()

    lm = dspy.LM(
        model=model,
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        default_headers=headers if headers else None,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    dspy.configure(lm=lm)
    return lm
