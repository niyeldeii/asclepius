"""
Prompt Library v1.0
Healthcare Prior Authorization Appeal System
"""

from .extraction_prompt import (
    get_extraction_prompt,
    PROMPT_VERSION as EXTRACTION_VERSION,
    PROMPT_ID as EXTRACTION_ID
)

from .appeal_generation_prompt import (
    get_appeal_prompt,
    PROMPT_VERSION as APPEAL_VERSION,
    PROMPT_ID as APPEAL_ID,
    DENIAL_REASON_TEMPLATES
)

__all__ = [
    'get_extraction_prompt',
    'get_appeal_prompt',
    'EXTRACTION_VERSION',
    'EXTRACTION_ID', 
    'APPEAL_VERSION',
    'APPEAL_ID',
    'DENIAL_REASON_TEMPLATES'
]
