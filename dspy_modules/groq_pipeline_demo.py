import os
import json

import dspy

from utils import configure_dspy_lm
from dspy_modules.modules import PriorAuthAppealPipeline


SAMPLE_DOC = """PATIENT: [REDACTED] | AGE: 58

ASSESSMENT:
1. Lumbar disc herniation L4-L5 with radiculopathy (M51.16) - SEVERE

IMAGING:
MRI Lumbar Spine (11/10/2024): Large left paracentral disc herniation at L4-L5 measuring 9mm with severe left L5 nerve root compression.

PLAN:
Recommend L4-L5 microdiscectomy (CPT 63030). Patient has failed conservative management:
- Physical therapy: 16 sessions over 4 months with minimal improvement
- Epidural steroid injections: 3 injections, temporary relief only (< 2 weeks each)
- Oral medications: NSAIDs, gabapentin, muscle relaxants - inadequate pain control

Attending Physician: Dr. [REDACTED], MD - Spine Surgery
"""


def main():
    configure_dspy_lm(
        model=os.environ.get("GROQ_MODEL", "moonshotai/kimi-k2-instruct-0905"),
        temperature=float(os.environ.get("DSPY_TEMPERATURE", "0.1")),
        max_tokens=int(os.environ.get("DSPY_MAX_TOKENS", "1200")),
    )

    pipeline = PriorAuthAppealPipeline(include_validation=True)

    denial_reason = os.environ.get("DENIAL_REASON", "Treatment not medically necessary")

    result = pipeline(
        clinical_document=SAMPLE_DOC,
        denial_reason=denial_reason,
        insurance_type=os.environ.get("INSURANCE_TYPE", "Commercial"),
    )

    def to_jsonable(x):
        try:
            return x.model_dump()
        except Exception:
            return x

    out = {
        "strategy": result.get("strategy"),
        "validation": result.get("validation"),
        "requires_human_review": result.get("requires_human_review"),
        "extraction": to_jsonable(result.get("extraction")),
        "appeal": to_jsonable(result.get("appeal")),
    }

    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
