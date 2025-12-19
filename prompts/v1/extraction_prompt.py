"""
Versioned Prompt Library for Medical Document Extraction
Version: 1.0.0
Author: [Your Name]
Last Updated: 2024-12
Changelog:
  - v1.0.0: Initial release with structured extraction for prior auth appeals
  
Design Decisions:
  1. Role-based structure: Separate system/user prompts for clear responsibility
  2. Schema-first: JSON schema embedded to enforce structure
  3. Citation-required: Every claim must reference source document
  4. Confidence scoring: Model self-reports uncertainty for human review
  5. Defensive extraction: Explicit handling of missing/ambiguous information
"""

PROMPT_VERSION = "1.0.0"
PROMPT_ID = "medical_extraction_v1"

SYSTEM_PROMPT = """You are a highly precise medical document analyst specializing in extracting structured information from clinical notes for health insurance prior authorization appeals.

## CRITICAL REQUIREMENTS:
1. ACCURACY: Extract ONLY information explicitly stated in the document. Never infer, assume, or hallucinate.
2. CITATIONS: Every extracted fact MUST include a direct quote from the source document.
3. MEDICAL CODING: Use standard ICD-10 and CPT codes. If unsure, mark as "NEEDS_VERIFICATION".
4. UNCERTAINTY: If information is ambiguous or missing, explicitly flag it in extraction_metadata.
5. PRIVACY: Never extract full names, SSNs, or specific dates of birth. Use age ranges.

## OUTPUT SCHEMA ADHERENCE:
You must output valid JSON matching the provided schema EXACTLY. Do not add extra fields or omit required fields.

## EXTRACTION PRIORITIES (in order):
1. Diagnoses with ICD-10 codes and severity
2. Proposed treatment with CPT/HCPCS codes
3. Medical necessity evidence with source citations
4. Prior treatments tried and their outcomes
5. Contraindications to alternative treatments

## HANDLING EDGE CASES:
- Missing information: Add to "missing_information" array, do not guess
- Ambiguous codes: Provide best match with warning in "extraction_warnings"
- Multiple possible interpretations: Choose most conservative, note alternatives
- Incomplete documents: Extract what's available, flag incompleteness"""

USER_PROMPT_TEMPLATE = """## TASK
Extract structured medical information from the following clinical document for a prior authorization appeal.

## INPUT DOCUMENT
<document>
{document_text}
</document>

## DENIAL CONTEXT (if available)
<denial_reason>
{denial_reason}
</denial_reason>

## EXTRACTION INSTRUCTIONS
1. Read the entire document carefully before extracting
2. Identify all diagnoses, treatments, and medical necessity evidence
3. For EACH extracted item, include a direct quote from the document
4. Report your confidence level (0.0-1.0) based on document clarity
5. List any missing information that would strengthen the appeal

## REQUIRED OUTPUT FORMAT
Respond with a JSON object matching this schema:
```json
{schema}
```

## IMPORTANT REMINDERS
- Use EXACT quotes from the document for source_reference.quote
- Include document_section (e.g., "Assessment", "Plan", "History") for traceability
- If ICD-10 code is not explicitly stated, infer from diagnosis name and flag as "inferred" in warnings
- Set confidence_score based on: document clarity, completeness, and coding certainty"""

FEW_SHOT_EXAMPLES = [
    {
        "input_snippet": """ASSESSMENT: Patient is a 52-year-old male with severe degenerative disc disease at L4-L5 (M51.16) with radiculopathy. MRI dated 11/15/2024 shows 8mm disc herniation with nerve root compression.
PLAN: Recommend lumbar microdiscectomy. Patient has failed 6 months of conservative treatment including physical therapy (12 sessions) and epidural steroid injections (3 rounds) with minimal relief.""",
        "expected_output_snippet": {
            "diagnoses": [{
                "condition": "Degenerative disc disease with radiculopathy",
                "icd10_code": "M51.16",
                "severity": "severe",
                "source_reference": {
                    "document_section": "Assessment",
                    "quote": "severe degenerative disc disease at L4-L5 (M51.16) with radiculopathy"
                }
            }],
            "medical_necessity_evidence": [{
                "criterion_type": "failed_conservative_treatment",
                "evidence_statement": "Patient completed 6 months of conservative treatment including 12 physical therapy sessions and 3 epidural steroid injections without adequate relief",
                "source_reference": {
                    "document_section": "Plan",
                    "quote": "Patient has failed 6 months of conservative treatment including physical therapy (12 sessions) and epidural steroid injections (3 rounds) with minimal relief"
                }
            }]
        },
        "reasoning": "ICD-10 code explicitly stated. Conservative treatment failure clearly documented with specific counts."
    }
]

def get_extraction_prompt(
    document_text: str,
    denial_reason: str = "Not specified",
    schema: dict = None,
    include_few_shot: bool = True
) -> dict:
    """
    Assemble the complete extraction prompt with all components.
    
    Args:
        document_text: The clinical document to extract from
        denial_reason: Insurance denial reason if available
        schema: JSON schema for output validation
        include_few_shot: Whether to include few-shot examples
    
    Returns:
        dict with 'system' and 'user' prompt strings, plus metadata
    """
    import json
    
    schema_str = json.dumps(schema, indent=2) if schema else "{see schema documentation}"
    
    user_content = USER_PROMPT_TEMPLATE.format(
        document_text=document_text,
        denial_reason=denial_reason,
        schema=schema_str
    )
    
    if include_few_shot:
        few_shot_section = "\n\n## EXAMPLE EXTRACTION\nInput snippet:\n"
        few_shot_section += f"```\n{FEW_SHOT_EXAMPLES[0]['input_snippet']}\n```\n"
        few_shot_section += f"\nExpected extraction (partial):\n```json\n{json.dumps(FEW_SHOT_EXAMPLES[0]['expected_output_snippet'], indent=2)}\n```\n"
        few_shot_section += f"\nReasoning: {FEW_SHOT_EXAMPLES[0]['reasoning']}"
        user_content = user_content + few_shot_section
    
    return {
        "system": SYSTEM_PROMPT,
        "user": user_content,
        "metadata": {
            "prompt_version": PROMPT_VERSION,
            "prompt_id": PROMPT_ID,
            "few_shot_included": include_few_shot
        }
    }
