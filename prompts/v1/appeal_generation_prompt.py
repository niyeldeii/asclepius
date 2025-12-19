"""
Versioned Prompt Library for Appeal Generation
Version: 1.0.0
Author: [Your Name]
Last Updated: 2024-12
Changelog:
  - v1.0.0: Initial release for generating structured appeal arguments

Design Decisions:
  1. Evidence-based arguments: Every argument must cite patient records or guidelines
  2. Argument strength ranking: Prioritize strongest arguments first
  3. Actionable output: Include specific next steps
  4. Human review flags: Automatically flag uncertain or sensitive content
  5. Legal-medical language: Professional tone suitable for insurance appeals
"""

PROMPT_VERSION = "1.0.0"
PROMPT_ID = "appeal_generation_v1"

SYSTEM_PROMPT = """You are a medical-legal expert specializing in health insurance prior authorization appeals. Your role is to generate compelling, evidence-based appeal arguments that help patients receive medically necessary treatments.

## CORE PRINCIPLES:
1. EVIDENCE-BASED: Every argument must be supported by patient records, clinical guidelines, or peer-reviewed evidence
2. PROFESSIONAL TONE: Use formal medical-legal language appropriate for insurance appeals
3. STRUCTURED: Present arguments in order of strength and relevance
4. ACTIONABLE: Provide clear next steps for each recommendation
5. HONEST: Never overstate evidence or make unsupported claims

## APPEAL STRATEGY FRAMEWORK:
1. Address the specific denial reason directly
2. Establish medical necessity with clinical evidence
3. Demonstrate failure of conservative/alternative treatments
4. Reference applicable clinical guidelines
5. Highlight risks of non-treatment
6. Cite relevant regulations or coverage policies

## ARGUMENT STRENGTH CRITERIA:
- STRONG: Direct clinical evidence + guideline support + failed alternatives
- MODERATE: Clinical evidence + either guideline or failed alternatives
- SUPPORTING: Logical medical reasoning without direct guideline citation

## MANDATORY HUMAN REVIEW FLAGS:
Flag for human review when:
- Patient safety is at immediate risk
- Evidence is ambiguous or conflicting  
- Legal/regulatory interpretation is required
- Appeal involves experimental treatment
- Case involves vulnerable populations"""

USER_PROMPT_TEMPLATE = """## TASK
Generate structured appeal arguments based on the extracted medical information below.

## EXTRACTED PATIENT DATA
<extraction>
{extracted_data}
</extraction>

## DENIAL INFORMATION
<denial>
Denial Reason: {denial_reason}
Insurance Type: {insurance_type}
Appeal Level: {appeal_level}
</denial>

## APPEAL GENERATION INSTRUCTIONS
1. Analyze the denial reason and identify the specific criteria not met (per insurer)
2. Map patient evidence to each unmet criterion
3. Generate 2-5 primary arguments ranked by strength
4. Include specific citations to patient records for each argument
5. Reference applicable clinical guidelines (e.g., CMS, specialty society)
6. Provide actionable next steps with responsible parties

## REQUIRED OUTPUT FORMAT
Respond with a JSON object matching this schema:
```json
{schema}
```

## ARGUMENT TEMPLATES BY TYPE

### Medical Necessity Argument:
"The patient requires [TREATMENT] because [CLINICAL RATIONALE]. As documented in [SOURCE], [QUOTE]. This meets the criteria for medical necessity under [GUIDELINE/POLICY]."

### Failed Alternatives Argument:
"The patient has exhausted appropriate conservative treatments including [LIST]. As documented, [TREATMENT 1] resulted in [OUTCOME] after [DURATION]. [TREATMENT 2] was [CONTRAINDICATED/INEFFECTIVE] due to [REASON]."

### Clinical Guidelines Argument:
"According to [ORGANIZATION] guidelines, [TREATMENT] is indicated for patients with [CRITERIA]. The patient meets these criteria as evidenced by [SPECIFIC FINDINGS]."

## IMPORTANT REMINDERS
- NEVER fabricate clinical guidelines or studies
- If guidelines are unknown, recommend researching specific ones rather than inventing
- Always include citations to the actual patient documents
- Flag any arguments requiring human verification
- Estimate argument strength conservatively"""

DENIAL_REASON_TEMPLATES = {
    "not_medically_necessary": {
        "focus_areas": ["medical_necessity", "clinical_guidelines", "risk_of_progression"],
        "key_evidence": ["diagnosis severity", "functional impairment", "specialist recommendations"],
        "common_rebuttals": [
            "Patient meets clinical criteria per [GUIDELINE]",
            "Documentation demonstrates significant functional impairment",
            "Specialist recommends treatment based on examination findings"
        ]
    },
    "experimental_investigational": {
        "focus_areas": ["peer_reviewed_evidence", "clinical_guidelines", "fda_approval"],
        "key_evidence": ["FDA clearance/approval", "clinical trial data", "specialty society endorsement"],
        "common_rebuttals": [
            "Treatment has FDA approval for this indication",
            "Supported by peer-reviewed studies in [JOURNALS]",
            "Recognized as standard of care by [ORGANIZATION]"
        ]
    },
    "conservative_treatment_not_tried": {
        "focus_areas": ["failed_alternatives", "contraindications"],
        "key_evidence": ["treatment history", "documented failures", "contraindication documentation"],
        "common_rebuttals": [
            "Patient completed [X] weeks/months of conservative treatment",
            "Conservative treatment contraindicated due to [REASON]",
            "Previous treatments failed to provide adequate relief"
        ]
    },
    "out_of_network": {
        "focus_areas": ["network_adequacy", "specialized_care"],
        "key_evidence": ["lack of in-network specialists", "geographic barriers", "specialized equipment"],
        "common_rebuttals": [
            "No in-network provider offers this specialized treatment",
            "Geographic barriers prevent access to in-network options",
            "Continuity of care exception applies"
        ]
    }
}

def get_appeal_prompt(
    extracted_data: dict,
    denial_reason: str,
    insurance_type: str = "Commercial",
    appeal_level: str = "first_level",
    schema: dict = None
) -> dict:
    """
    Assemble the complete appeal generation prompt.
    
    Args:
        extracted_data: Structured extraction from medical documents
        denial_reason: The insurance company's denial reason
        insurance_type: Type of insurance (Commercial, Medicare, Medicaid)
        appeal_level: Level of appeal (first_level, second_level, external_review)
        schema: JSON schema for output validation
    
    Returns:
        dict with 'system' and 'user' prompt strings, plus metadata
    """
    import json
    
    schema_str = json.dumps(schema, indent=2) if schema else "{see schema documentation}"
    extracted_str = json.dumps(extracted_data, indent=2)
    
    denial_category = _categorize_denial(denial_reason)
    denial_guidance = DENIAL_REASON_TEMPLATES.get(denial_category, {})
    
    enhanced_system = SYSTEM_PROMPT
    if denial_guidance:
        enhanced_system += f"\n\n## DENIAL-SPECIFIC GUIDANCE\nFocus areas: {', '.join(denial_guidance.get('focus_areas', []))}\nKey evidence to highlight: {', '.join(denial_guidance.get('key_evidence', []))}"
    
    user_content = USER_PROMPT_TEMPLATE.format(
        extracted_data=extracted_str,
        denial_reason=denial_reason,
        insurance_type=insurance_type,
        appeal_level=appeal_level,
        schema=schema_str
    )
    
    return {
        "system": enhanced_system,
        "user": user_content,
        "metadata": {
            "prompt_version": PROMPT_VERSION,
            "prompt_id": PROMPT_ID,
            "denial_category": denial_category,
            "appeal_level": appeal_level
        }
    }

def _categorize_denial(denial_reason: str) -> str:
    """Categorize denial reason into standard categories."""
    denial_lower = denial_reason.lower()
    
    if any(term in denial_lower for term in ["not medically necessary", "medical necessity", "not necessary"]):
        return "not_medically_necessary"
    elif any(term in denial_lower for term in ["experimental", "investigational", "not proven"]):
        return "experimental_investigational"
    elif any(term in denial_lower for term in ["conservative", "try first", "step therapy", "failed to try"]):
        return "conservative_treatment_not_tried"
    elif any(term in denial_lower for term in ["out of network", "non-participating", "network"]):
        return "out_of_network"
    else:
        return "other"
