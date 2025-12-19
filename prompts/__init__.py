"""
Versioned Prompt Library
Import the latest stable version by default
"""

from .v1 import (
    get_extraction_prompt,
    get_appeal_prompt,
    EXTRACTION_VERSION,
    APPEAL_VERSION,
    DENIAL_REASON_TEMPLATES
)

LIBRARY_VERSION = "1.0.0"
