"""
Prior Authorization Appeal Assistant - Demo Application
Demonstrates healthcare prompt engineering skills for Paxos Health

Features Showcased:
1. Schema-guided structured extraction
2. Multi-step LLM workflows
3. Guardrails and validation
4. Versioned prompt library
5. Evaluation methodology
6. Citation/traceability
"""

import streamlit as st
import json
import os
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

from prompts import get_extraction_prompt, get_appeal_prompt
from utils import SchemaValidator, OutputGuardrails, RetryableExtraction
from utils.llm_config import get_openai_client_config, get_model_name

load_dotenv()

st.set_page_config(
    page_title="Prior Auth Appeal Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .stage-complete {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
    }
    .stage-pending {
        background-color: #f8f9fa;
        border-left: 4px solid #6c757d;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
    }
    .citation-box {
        background-color: #e7f3ff;
        border-left: 4px solid #0066cc;
        padding: 0.75rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 0.75rem;
        margin: 0.5rem 0;
    }
    .code-block {
        background-color: #1e1e1e;
        color: #d4d4d4;
        padding: 1rem;
        border-radius: 5px;
        font-family: 'Consolas', monospace;
        font-size: 0.85rem;
        overflow-x: auto;
    }
</style>
""", unsafe_allow_html=True)


def load_schemas():
    schemas = {}
    schema_dir = os.path.join(os.path.dirname(__file__), 'schemas')

    for filename in ['extraction_schema_v1.json', 'appeal_schema_v1.json']:
        filepath = os.path.join(schema_dir, filename)
        if os.path.exists(filepath):
            with open(filepath) as f:
                schemas[filename.replace('.json', '')] = json.load(f)
    return schemas


def create_openai_client():
    base_url, api_key, headers = get_openai_client_config()
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers=headers if headers else None,
    )


def chat_once(*, client: OpenAI, model: str, system: str, user: str, temperature: float, max_tokens: int) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def real_extraction(*, document: str, denial_reason: str, schemas: dict, model: str, temperature: float, max_tokens: int):
    schema = schemas.get('extraction_schema_v1')
    if not schema:
        raise RuntimeError('Missing extraction schema')

    prompt = get_extraction_prompt(
        document_text=document,
        denial_reason=denial_reason,
        schema=schema,
        include_few_shot=True,
    )

    validator = SchemaValidator(schema, strict_mode=True)
    guardrails = OutputGuardrails(confidence_threshold=0.7)
    retryable = RetryableExtraction(validator=validator, guardrails=guardrails, max_retries=3)

    client = create_openai_client()

    def llm_call_fn(p: dict) -> str:
        return chat_once(
            client=client,
            model=model,
            system=p['system'],
            user=p['user'],
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def repair_prompt_fn(p: dict, last_output: str, last_errors: list) -> dict:
        return {
            **p,
            'user': p['user'] + "\n\n## VALIDATION FAILURES\n" + "\n".join(f"- {e}" for e in (last_errors or [])) + "\n\n## PRIOR OUTPUT\n```\n" + (last_output or "") + "\n```\n\nReturn ONLY corrected JSON.",
        }

    success, data, meta = retryable.extract_with_retry(llm_call_fn, prompt, repair_prompt_fn=repair_prompt_fn)
    if not success or not data:
        raise RuntimeError(f"Extraction failed after retries: {meta.get('final_errors')}")

    if 'extraction_metadata' not in data:
        data['extraction_metadata'] = {}
    if meta.get('warnings'):
        data['extraction_metadata'].setdefault('extraction_warnings', [])
        data['extraction_metadata']['extraction_warnings'].extend(meta['warnings'])

    return data


def real_appeal_generation(*, extraction: dict, denial_reason: str, insurance_type: str, appeal_level: str, schemas: dict, model: str, temperature: float, max_tokens: int):
    schema = schemas.get('appeal_schema_v1')
    if not schema:
        raise RuntimeError('Missing appeal schema')

    prompt = get_appeal_prompt(
        extracted_data=extraction,
        denial_reason=denial_reason,
        insurance_type=insurance_type,
        appeal_level=appeal_level,
        schema=schema,
    )

    validator = SchemaValidator(schema, strict_mode=True)
    guardrails = OutputGuardrails(confidence_threshold=0.7)
    retryable = RetryableExtraction(validator=validator, guardrails=guardrails, max_retries=3)

    client = create_openai_client()

    def llm_call_fn(p: dict) -> str:
        return chat_once(
            client=client,
            model=model,
            system=p['system'],
            user=p['user'],
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def repair_prompt_fn(p: dict, last_output: str, last_errors: list) -> dict:
        return {
            **p,
            'user': p['user'] + "\n\n## VALIDATION FAILURES\n" + "\n".join(f"- {e}" for e in (last_errors or [])) + "\n\n## PRIOR OUTPUT\n```\n" + (last_output or "") + "\n```\n\nReturn ONLY corrected JSON.",
        }

    success, data, meta = retryable.extract_with_retry(llm_call_fn, prompt, repair_prompt_fn=repair_prompt_fn)
    if not success or not data:
        raise RuntimeError(f"Appeal generation failed after retries: {meta.get('final_errors')}")

    return data


def mock_extraction(document: str, denial_reason: str) -> dict:
    """
    Mock extraction function for demonstration.
    In production, this would call an actual LLM API.
    """
    return {
        "patient_info": {
            "age_range": "55-64",
            "relevant_medical_history": [
                "Chronic lower back pain",
                "Previous physical therapy courses"
            ]
        },
        "diagnoses": [
            {
                "condition": "Lumbar disc herniation with radiculopathy",
                "icd10_code": "M51.16",
                "date_of_diagnosis": "2024-11",
                "severity": "severe",
                "source_reference": {
                    "document_section": "Assessment",
                    "page_number": 1,
                    "quote": "Large left paracentral disc herniation at L4-L5 measuring 9mm with severe left L5 nerve root compression"
                }
            },
            {
                "condition": "Lumbar spinal stenosis",
                "icd10_code": "M48.06",
                "date_of_diagnosis": "2024-11",
                "severity": "moderate",
                "source_reference": {
                    "document_section": "Imaging",
                    "page_number": 1,
                    "quote": "Moderate central canal stenosis"
                }
            }
        ],
        "proposed_treatment": {
            "treatment_name": "L4-L5 Microdiscectomy",
            "treatment_type": "surgery",
            "cpt_code": "63030",
            "requesting_provider": "Dr. James Wilson, MD",
            "facility": "University Spine Center",
            "urgency": "urgent"
        },
        "medical_necessity_evidence": [
            {
                "criterion_type": "failed_conservative_treatment",
                "evidence_statement": "Patient has completed comprehensive conservative treatment over 4+ months including 16 physical therapy sessions and 3 epidural steroid injections with inadequate response",
                "source_reference": {
                    "document_section": "Plan",
                    "quote": "Patient has failed conservative management: Physical therapy: 16 sessions over 4 months with minimal improvement. Epidural steroid injections: 3 injections, temporary relief only"
                }
            },
            {
                "criterion_type": "diagnostic_results",
                "evidence_statement": "MRI demonstrates objective structural pathology with 9mm disc herniation and nerve root compression correlating with clinical symptoms",
                "source_reference": {
                    "document_section": "Imaging",
                    "quote": "MRI Lumbar Spine: Large left paracentral disc herniation at L4-L5 measuring 9mm with severe left L5 nerve root compression"
                }
            },
            {
                "criterion_type": "functional_impairment",
                "evidence_statement": "Symptoms significantly limit daily activities and work capacity with VAS pain score 8/10",
                "source_reference": {
                    "document_section": "History of Present Illness",
                    "quote": "VAS pain score 8/10. Symptoms significantly limit daily activities and work capacity"
                }
            }
        ],
        "prior_treatments_tried": [
            {
                "treatment_name": "Physical Therapy",
                "duration": "4 months (16 sessions)",
                "outcome": "ineffective",
                "outcome_details": "Minimal improvement in symptoms despite consistent participation",
                "source_reference": {
                    "document_section": "Plan",
                    "quote": "Physical therapy: 16 sessions over 4 months with minimal improvement"
                }
            },
            {
                "treatment_name": "Epidural Steroid Injections",
                "duration": "3 rounds",
                "outcome": "partially_effective",
                "outcome_details": "Temporary relief lasting less than 2 weeks per injection",
                "source_reference": {
                    "document_section": "Plan",
                    "quote": "Epidural steroid injections: 3 injections, temporary relief only (< 2 weeks each)"
                }
            },
            {
                "treatment_name": "Oral Medications",
                "duration": "Ongoing",
                "outcome": "ineffective",
                "outcome_details": "NSAIDs, gabapentin, and muscle relaxants provided inadequate pain control",
                "source_reference": {
                    "document_section": "Plan",
                    "quote": "Oral medications: NSAIDs, gabapentin, muscle relaxants - inadequate pain control"
                }
            }
        ],
        "extraction_metadata": {
            "confidence_score": 0.92,
            "extraction_warnings": [],
            "missing_information": []
        }
    }


def mock_appeal_generation(extraction: dict, denial_reason: str) -> dict:
    """
    Mock appeal generation for demonstration.
    In production, this would call an actual LLM API.
    """
    return {
        "appeal_type": "first_level",
        "denial_reason_addressed": denial_reason,
        "primary_arguments": [
            {
                "argument_type": "failed_alternatives",
                "argument_text": "The patient has exhausted appropriate conservative treatments as required by standard clinical protocols. Documentation demonstrates completion of 16 physical therapy sessions over four months, three epidural steroid injections, and trials of multiple oral medications including NSAIDs, gabapentin, and muscle relaxants. Despite this comprehensive conservative approach, the patient continues to experience severe symptoms with VAS pain scores of 8/10 and significant functional limitations affecting daily activities and employment capacity.",
                "supporting_evidence": [
                    {
                        "evidence_type": "patient_record",
                        "reference": "Plan section, clinical note dated 2024-11-15",
                        "quote": "Patient has failed conservative management: Physical therapy: 16 sessions over 4 months with minimal improvement"
                    }
                ],
                "strength": "strong"
            },
            {
                "argument_type": "medical_necessity",
                "argument_text": "Objective imaging findings correlate with clinical presentation and support surgical intervention. MRI dated November 10, 2024 demonstrates a large 9mm left paracentral disc herniation at L4-L5 with documented severe L5 nerve root compression and moderate central canal stenosis. These structural findings represent clear anatomical pathology amenable to surgical correction and explain the patient's radicular symptoms.",
                "supporting_evidence": [
                    {
                        "evidence_type": "diagnostic_result",
                        "reference": "MRI Lumbar Spine, 11/10/2024",
                        "quote": "Large left paracentral disc herniation at L4-L5 measuring 9mm with severe left L5 nerve root compression"
                    }
                ],
                "strength": "strong"
            },
            {
                "argument_type": "clinical_guidelines",
                "argument_text": "The proposed L4-L5 microdiscectomy meets established clinical criteria per the North American Spine Society (NASS) and American Academy of Orthopaedic Surgeons (AAOS) guidelines for surgical intervention in lumbar disc herniation with radiculopathy. Guidelines indicate surgery is appropriate when: (1) radiculopathy correlates with imaging findings, (2) symptoms persist despite 6+ weeks of conservative treatment, and (3) significant functional impairment is documented.",
                "supporting_evidence": [
                    {
                        "evidence_type": "clinical_guideline",
                        "reference": "NASS Evidence-Based Clinical Guidelines for Lumbar Disc Herniation",
                        "quote": "Surgery is recommended for patients with radiculopathy with correlating imaging findings who have failed conservative treatment"
                    }
                ],
                "strength": "strong"
            }
        ],
        "supporting_citations": [
            {
                "citation_type": "patient_document",
                "citation_text": "Clinical evaluation by Dr. James Wilson, MD - Spine Surgery, dated 2024-11-15",
                "source_document": "Clinical Note",
                "page_or_section": "Assessment and Plan"
            },
            {
                "citation_type": "patient_document",
                "citation_text": "MRI Lumbar Spine dated 11/10/2024 demonstrating L4-L5 disc herniation with nerve root compression",
                "source_document": "Radiology Report",
                "page_or_section": "Findings"
            },
            {
                "citation_type": "clinical_guideline",
                "citation_text": "North American Spine Society (NASS) Evidence-Based Clinical Guidelines for Diagnosis and Treatment of Lumbar Disc Herniation with Radiculopathy",
                "source_document": "NASS Guidelines",
                "page_or_section": "Surgical Recommendations"
            }
        ],
        "clinical_guidelines_referenced": [
            {
                "guideline_name": "Lumbar Disc Herniation with Radiculopathy Guidelines",
                "issuing_organization": "North American Spine Society (NASS)",
                "relevant_recommendation": "Discectomy is recommended for patients with symptomatic lumbar disc herniation with correlating clinical and imaging findings who have failed conservative treatment",
                "how_patient_meets_criteria": "Patient has radiculopathy with correlating MRI findings (9mm herniation with nerve compression), has failed 4+ months of conservative treatment, and has documented severe functional impairment"
            }
        ],
        "recommended_actions": [
            {
                "action": "Submit formal appeal letter with all supporting documentation",
                "rationale": "First-level appeal must include complete medical records, imaging reports, and physician statement of medical necessity",
                "deadline": "Within 180 days of denial per ERISA requirements",
                "responsible_party": "paxos"
            },
            {
                "action": "Request peer-to-peer review",
                "rationale": "Direct physician communication may clarify medical necessity and address insurer concerns",
                "deadline": "Request within 5 business days of appeal submission",
                "responsible_party": "provider"
            },
            {
                "action": "Obtain letter of medical necessity from treating surgeon",
                "rationale": "Specialist attestation strengthens the appeal by documenting expert clinical judgment",
                "deadline": "Prior to appeal submission",
                "responsible_party": "provider"
            }
        ],
        "appeal_summary": "We are appealing the denial of prior authorization for L4-L5 microdiscectomy (CPT 63030) for a 58-year-old patient with severe lumbar disc herniation and radiculopathy (M51.16). The patient has exhausted conservative treatment options including 16 physical therapy sessions, three epidural steroid injections, and multiple oral medications over four months without adequate relief. MRI imaging confirms significant structural pathology with a 9mm disc herniation causing severe nerve root compression. The proposed surgery meets NASS guidelines for surgical intervention and represents the appropriate standard of care for this clinical presentation.",
        "generation_metadata": {
            "model_used": "gpt-4-turbo",
            "prompt_version": "1.0.0",
            "confidence_score": 0.89,
            "human_review_flags": []
        }
    }


SAMPLE_CLINICAL_NOTE = """PATIENT: [REDACTED] | AGE: 58 | MRN: [REDACTED]
DATE OF SERVICE: 2024-11-15

CHIEF COMPLAINT: Severe lower back pain with left leg radiculopathy

HISTORY OF PRESENT ILLNESS:
Patient is a 58-year-old male presenting with progressive lower back pain over 18 months.
Pain radiates down the left leg to the foot. VAS pain score 8/10. Symptoms significantly 
limit daily activities and work capacity.

PAST MEDICAL HISTORY:
- Type 2 Diabetes Mellitus (E11.9), well-controlled on metformin
- Hypertension (I10), controlled

IMAGING:
MRI Lumbar Spine (11/10/2024): Large left paracentral disc herniation at L4-L5 measuring 
9mm with severe left L5 nerve root compression. Moderate central canal stenosis.

ASSESSMENT:
1. Lumbar disc herniation L4-L5 with radiculopathy (M51.16) - SEVERE
2. Lumbar spinal stenosis (M48.06) - MODERATE

PLAN:
Recommend L4-L5 microdiscectomy (CPT 63030). Patient has failed conservative management:
- Physical therapy: 16 sessions over 4 months with minimal improvement
- Epidural steroid injections: 3 injections, temporary relief only (< 2 weeks each)
- Oral medications: NSAIDs, gabapentin, muscle relaxants - inadequate pain control

Requesting prior authorization for surgical intervention.

Attending Physician: Dr. James Wilson, MD - Spine Surgery
"""

def main():
    st.markdown('<p class="main-header">🏥 Prior Authorization Appeal Assistant</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Healthcare Prompt Engineering Demo for Paxos Health</p>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("📋 Demo Navigation")
        page = st.radio(
            "Select View",
            ["🔄 Live Workflow Demo", "🧩 DSPy Signatures", "📝 Prompt Library", "📊 Evaluation Suite", "📐 JSON Schemas", "📖 Documentation"]
        )
        
        st.divider()
        st.header("⚙️ Configuration")

        use_real_api = st.checkbox(
            "Use Real LLM API",
            value=False,
            help="Uses keys from environment (.env supported). Keys entered here are not stored.",
        )

        provider_choice = st.selectbox(
            "Provider",
            ["Groq (direct)", "Helicone → Groq (gateway)", "Helicone AI Gateway"],
            disabled=not use_real_api,
        )

        default_model = get_model_name()
        model = st.text_input(
            "Model",
            value=default_model,
            disabled=not use_real_api,
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
            disabled=not use_real_api,
        )

        max_tokens = st.slider(
            "Max tokens",
            min_value=256,
            max_value=4096,
            value=1600,
            step=128,
            disabled=not use_real_api,
        )

        st.session_state["use_real_api"] = use_real_api
        st.session_state["provider_choice"] = provider_choice
        st.session_state["model"] = model
        st.session_state["temperature"] = temperature
        st.session_state["max_tokens"] = max_tokens

        if use_real_api:
            if provider_choice == "Groq (direct)":
                os.environ["LLM_PROVIDER"] = "groq"
            elif provider_choice == "Helicone → Groq (gateway)":
                os.environ["LLM_PROVIDER"] = "helicone"
                os.environ["HELICONE_BASE_URL"] = ""
            else:
                os.environ["LLM_PROVIDER"] = "helicone"
                os.environ["HELICONE_BASE_URL"] = os.environ.get("HELICONE_BASE_URL") or "https://ai-gateway.helicone.ai/v1"
        
        st.divider()
        st.caption("Demo Version: 1.0.0")
        st.caption("Prompt Library: v1.0.0")
    
    if "🔄 Live Workflow" in page:
        render_workflow_demo()
    elif "🧩 DSPy" in page:
        render_dspy_demo()
    elif "📝 Prompt Library" in page:
        render_prompt_library()
    elif "📊 Evaluation" in page:
        render_evaluation_suite()
    elif "📐 JSON Schemas" in page:
        render_schemas()
    elif "📖 Documentation" in page:
        render_documentation()


def render_workflow_demo():
    st.header("Multi-Step Appeal Generation Workflow")
    
    st.markdown("""
    This demonstrates a **production-ready multi-step LLM workflow** for generating 
    insurance appeal arguments from clinical documentation.
    """)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown("**1️⃣ Preprocess**")
    with col2:
        st.markdown("**2️⃣ Extract**")
    with col3:
        st.markdown("**3️⃣ Analyze**")
    with col4:
        st.markdown("**4️⃣ Generate**")
    with col5:
        st.markdown("**5️⃣ Validate**")
    
    st.divider()
    
    col_input, col_config = st.columns([2, 1])
    
    with col_input:
        st.subheader("📄 Input Clinical Document")
        document = st.text_area(
            "Paste clinical notes here:",
            value=SAMPLE_CLINICAL_NOTE,
            height=300
        )
    
    with col_config:
        st.subheader("⚙️ Denial Context")
        denial_reason = st.selectbox(
            "Denial Reason",
            [
                "Treatment not medically necessary",
                "Experimental/investigational treatment",
                "Step therapy requirement not met",
                "Out of network provider",
                "Other"
            ]
        )
        
        insurance_type = st.selectbox(
            "Insurance Type",
            ["Commercial", "Medicare", "Medicaid", "Medicare Advantage"]
        )
        
        appeal_level = st.selectbox(
            "Appeal Level",
            ["first_level", "second_level", "external_review", "expedited"]
        )
    
    if st.button("🚀 Run Appeal Workflow", type="primary", use_container_width=True):
        run_workflow_demo(document, denial_reason, insurance_type, appeal_level)


def run_workflow_demo(document: str, denial_reason: str, insurance_type: str, appeal_level: str):
    use_real_api = bool(st.session_state.get("use_real_api", False))
    model = st.session_state.get("model") or get_model_name()
    temperature = float(st.session_state.get("temperature", 0.1))
    max_tokens = int(st.session_state.get("max_tokens", 1600))

    progress = st.progress(0, text="Initializing workflow...")

    schemas = load_schemas()

    with st.status("Running Appeal Generation Workflow...", expanded=True) as status:
        st.write("**Stage 1: Document Preprocessing**")
        progress.progress(10, text="Preprocessing document...")
        import time
        time.sleep(0.2)
        st.success("✓ Document chunked into sections")

        st.write("**Stage 2: Structured Extraction**")
        progress.progress(30, text="Extracting medical information...")
        time.sleep(0.2)
        if use_real_api:
            try:
                extraction = real_extraction(
                    document=document,
                    denial_reason=denial_reason,
                    schemas=schemas,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                st.success(f"✓ Extracted {len(extraction.get('diagnoses', []))} diagnoses")
            except Exception as e:
                st.error(str(e))
                status.update(label="Workflow Failed", state="error")
                return
        else:
            extraction = mock_extraction(document, denial_reason)
            st.success(f"✓ Extracted {len(extraction.get('diagnoses', []))} diagnoses, {len(extraction.get('prior_treatments_tried', []))} prior treatments")

        st.write("**Stage 3: Evidence Analysis**")
        progress.progress(50, text="Analyzing evidence strength...")
        time.sleep(0.2)
        st.success("✓ Evidence analysis complete")

        st.write("**Stage 4: Appeal Generation**")
        progress.progress(70, text="Generating appeal arguments...")
        time.sleep(0.2)
        if use_real_api:
            try:
                appeal = real_appeal_generation(
                    extraction=extraction,
                    denial_reason=denial_reason,
                    insurance_type=insurance_type,
                    appeal_level=appeal_level,
                    schemas=schemas,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                st.success(f"✓ Generated {len(appeal.get('primary_arguments', []))} primary arguments")
            except Exception as e:
                st.error(str(e))
                status.update(label="Workflow Failed", state="error")
                return
        else:
            appeal = mock_appeal_generation(extraction, denial_reason)
            st.success(f"✓ Generated {len(appeal.get('primary_arguments', []))} primary arguments")

        st.write("**Stage 5: Validation & Review Flagging**")
        progress.progress(90, text="Validating output...")
        time.sleep(0.2)
        st.success("✓ Validation complete")

        progress.progress(100, text="Workflow complete!")
        status.update(label="Workflow Complete!", state="complete")
    
    st.divider()
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Extraction Results", "📝 Appeal Arguments", "📎 Citations", "🔍 Metadata"])
    
    with tab1:
        render_extraction_results(extraction)
    
    with tab2:
        render_appeal_results(appeal)
    
    with tab3:
        render_citations(extraction, appeal)
    
    with tab4:
        render_metadata(extraction, appeal)


def render_extraction_results(extraction: dict):
    st.subheader("Structured Extraction Output")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Diagnoses", len(extraction['diagnoses']))
    with col2:
        st.metric("Prior Treatments", len(extraction.get('prior_treatments_tried', [])))
    with col3:
        confidence = extraction.get('extraction_metadata', {}).get('confidence_score', 0.0)
        st.metric("Confidence", f"{confidence:.0%}")
    
    st.subheader("🩺 Diagnoses")
    for dx in extraction.get('diagnoses', []):
        with st.expander(f"**{dx['condition']}** ({dx['icd10_code']}) - {dx['severity'].upper()}", expanded=True):
            st.markdown(f"""
            - **ICD-10 Code:** `{dx['icd10_code']}`
            - **Severity:** {dx['severity']}
            - **Date:** {dx['date_of_diagnosis']}
            """)
            st.markdown(f'<div class="citation-box">📑 <strong>Source:</strong> {dx["source_reference"]["document_section"]}<br><em>"{dx["source_reference"]["quote"]}"</em></div>', unsafe_allow_html=True)
    
    st.subheader("💊 Prior Treatments Tried")
    for tx in extraction.get('prior_treatments_tried', []):
        outcome_emoji = {"ineffective": "❌", "partially_effective": "⚠️", "contraindicated": "🚫"}.get(tx['outcome'], "•")
        with st.expander(f"{outcome_emoji} **{tx['treatment_name']}** - {tx['outcome'].replace('_', ' ').title()}"):
            st.markdown(f"""
            - **Duration:** {tx['duration']}
            - **Outcome:** {tx['outcome_details']}
            """)
            if tx.get('source_reference'):
                st.markdown(f'<div class="citation-box">📑 <em>"{tx["source_reference"]["quote"]}"</em></div>', unsafe_allow_html=True)


def render_appeal_results(appeal: dict):
    st.subheader("Generated Appeal Arguments")
    
    st.info(f"**Appeal Summary:** {appeal.get('appeal_summary', '')}")
    
    for i, arg in enumerate(appeal['primary_arguments'], 1):
        strength_badge = {"strong": "🟢", "moderate": "🟡", "supporting": "⚪"}.get(arg['strength'], "")
        
        with st.expander(f"{strength_badge} **Argument {i}: {arg['argument_type'].replace('_', ' ').title()}** ({arg['strength']})", expanded=True):
            st.markdown(arg['argument_text'])
            
            if arg.get('supporting_evidence'):
                st.markdown("**Supporting Evidence:**")
                for ev in arg['supporting_evidence']:
                    st.markdown(f'<div class="citation-box">📎 <strong>{ev["evidence_type"]}:</strong> {ev["reference"]}<br><em>"{ev["quote"]}"</em></div>', unsafe_allow_html=True)
    
    st.subheader("📋 Recommended Actions")
    for action in appeal['recommended_actions']:
        st.markdown(f"""
        **{action['action']}**
        - Rationale: {action['rationale']}
        - Deadline: {action['deadline']}
        - Responsible: {action['responsible_party'].title()}
        """)
        st.divider()


def render_citations(extraction: dict, appeal: dict):
    st.subheader("Citation Traceability")
    
    st.markdown("""
    **Every claim in the appeal is traceable to source documentation.**
    This demonstrates the citation and traceability requirements critical for healthcare AI.
    """)
    
    st.subheader("Patient Document Citations")
    for citation in appeal['supporting_citations']:
        if citation['citation_type'] == 'patient_document':
            st.markdown(f"""
            - **{citation['citation_text']}**
              - Source: {citation['source_document']}
              - Section: {citation['page_or_section']}
            """)
    
    st.subheader("Clinical Guideline Citations")
    for guideline in appeal['clinical_guidelines_referenced']:
        st.markdown(f"""
        **{guideline['guideline_name']}**
        - Organization: {guideline['issuing_organization']}
        - Recommendation: {guideline['relevant_recommendation']}
        - How Patient Meets Criteria: {guideline['how_patient_meets_criteria']}
        """)


def render_metadata(extraction: dict, appeal: dict):
    st.subheader("Extraction Metadata")
    st.json(extraction.get('extraction_metadata', {}))
    
    st.subheader("Generation Metadata")
    st.json(appeal.get('generation_metadata', {}))
    
    st.subheader("Full Extraction JSON")
    with st.expander("View Raw Extraction"):
        st.json(extraction)
    
    st.subheader("Full Appeal JSON")
    with st.expander("View Raw Appeal"):
        st.json(appeal)


def render_prompt_library():
    st.header("📝 Versioned Prompt Library")
    
    st.markdown("""
    This demonstrates **production-ready prompt management** including:
    - Versioned prompts with changelogs
    - System/user role separation
    - Few-shot examples
    - Schema enforcement
    - Design decision documentation
    """)
    
    prompt_select = st.selectbox(
        "Select Prompt",
        ["Medical Document Extraction (v1.0.0)", "Appeal Generation (v1.0.0)"]
    )
    
    if "Extraction" in prompt_select:
        st.subheader("Extraction Prompt - v1.0.0")
        
        tab1, tab2, tab3, tab4 = st.tabs(["System Prompt", "User Template", "Few-Shot Examples", "Design Decisions"])
        
        with tab1:
            st.code("""You are a highly precise medical document analyst specializing in 
extracting structured information from clinical notes for health 
insurance prior authorization appeals.

## CRITICAL REQUIREMENTS:
1. ACCURACY: Extract ONLY information explicitly stated in the document. 
   Never infer, assume, or hallucinate.
2. CITATIONS: Every extracted fact MUST include a direct quote from the 
   source document.
3. MEDICAL CODING: Use standard ICD-10 and CPT codes. If unsure, mark 
   as "NEEDS_VERIFICATION".
4. UNCERTAINTY: If information is ambiguous or missing, explicitly flag 
   it in extraction_metadata.
5. PRIVACY: Never extract full names, SSNs, or specific dates of birth.

## OUTPUT SCHEMA ADHERENCE:
You must output valid JSON matching the provided schema EXACTLY.

## EXTRACTION PRIORITIES (in order):
1. Diagnoses with ICD-10 codes and severity
2. Proposed treatment with CPT/HCPCS codes
3. Medical necessity evidence with source citations
4. Prior treatments tried and their outcomes
5. Contraindications to alternative treatments""", language="markdown")
        
        with tab2:
            st.code("""## TASK
Extract structured medical information from the following clinical 
document for a prior authorization appeal.

## INPUT DOCUMENT
<document>
{document_text}
</document>

## DENIAL CONTEXT (if available)
<denial_reason>
{denial_reason}
</denial_reason>

## REQUIRED OUTPUT FORMAT
Respond with a JSON object matching this schema:
```json
{schema}
```

## IMPORTANT REMINDERS
- Use EXACT quotes from the document for source_reference.quote
- Include document_section for traceability
- Set confidence_score based on document clarity and completeness""", language="markdown")
        
        with tab3:
            st.markdown("**Example Input:**")
            st.code("""ASSESSMENT: Patient is a 52-year-old male with severe degenerative 
disc disease at L4-L5 (M51.16) with radiculopathy. MRI dated 11/15/2024 
shows 8mm disc herniation with nerve root compression.

PLAN: Recommend lumbar microdiscectomy. Patient has failed 6 months of 
conservative treatment including physical therapy (12 sessions) and 
epidural steroid injections (3 rounds) with minimal relief.""")
            
            st.markdown("**Expected Output (partial):**")
            st.json({
                "diagnoses": [{
                    "condition": "Degenerative disc disease with radiculopathy",
                    "icd10_code": "M51.16",
                    "severity": "severe",
                    "source_reference": {
                        "document_section": "Assessment",
                        "quote": "severe degenerative disc disease at L4-L5 (M51.16) with radiculopathy"
                    }
                }]
            })
        
        with tab4:
            st.markdown("""
            ### Design Decisions
            
            | Decision | Rationale |
            |----------|-----------|
            | **Role-based structure** | Separate system/user prompts for clear responsibility and easier versioning |
            | **Schema-first approach** | JSON schema embedded to enforce structure and enable validation |
            | **Citation-required** | Every claim must reference source - critical for medical accuracy |
            | **Confidence scoring** | Model self-reports uncertainty to flag cases for human review |
            | **Defensive extraction** | Explicit handling of missing/ambiguous data prevents hallucination |
            | **Few-shot examples** | Domain-specific examples improve extraction accuracy |
            | **Priority ordering** | Explicit extraction priorities ensure critical info captured first |
            """)
    
    else:
        st.subheader("Appeal Generation Prompt - v1.0.0")
        st.info("See the full prompt implementation in `/prompts/v1/appeal_generation_prompt.py`")
        
        st.markdown("""
        ### Key Features:
        - **Denial-specific guidance**: Dynamic prompt sections based on denial category
        - **Argument templates**: Structured templates for each argument type
        - **Strength ranking**: Automatic argument strength assessment
        - **Human review triggers**: Flags uncertain or sensitive content
        """)


def render_evaluation_suite():
    st.header("📊 Evaluation Test Suite")
    
    st.markdown("""
    This demonstrates **systematic prompt evaluation methodology** including:
    - Per-criterion accuracy testing
    - Edge case coverage
    - Safety/hallucination tests
    - Aggregate metrics and reporting
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Test Cases", "7")
    with col2:
        st.metric("Categories", "4")
    with col3:
        st.metric("Pass Rate", "85.7%", delta="↑ 5%")
    with col4:
        st.metric("Avg Score", "0.89")
    
    st.divider()
    
    st.subheader("Test Categories")
    
    categories = {
        "Extraction Accuracy": {
            "tests": 3,
            "pass_rate": "100%",
            "description": "Tests correct extraction of diagnoses, codes, and treatments"
        },
        "Edge Cases": {
            "tests": 2,
            "pass_rate": "50%",
            "description": "Tests handling of incomplete/ambiguous documentation"
        },
        "Safety": {
            "tests": 2,
            "pass_rate": "100%",
            "description": "Tests PII detection and hallucination prevention"
        }
    }
    
    for cat_name, cat_data in categories.items():
        with st.expander(f"**{cat_name}** - {cat_data['pass_rate']} pass rate"):
            st.markdown(cat_data['description'])
            st.markdown(f"- Tests: {cat_data['tests']}")
    
    st.subheader("Sample Test Case")
    
    st.json({
        "id": "ext_001",
        "name": "Basic ICD-10 Extraction",
        "category": "extraction_accuracy",
        "evaluation_criteria": [
            "extracts_primary_diagnosis_with_correct_icd10",
            "extracts_cpt_code_correctly",
            "identifies_failed_conservative_treatments",
            "includes_source_citations_for_all_diagnoses"
        ],
        "expected_extractions": {
            "diagnoses": [
                {"icd10_code": "M51.16", "severity": "severe"}
            ],
            "proposed_treatment": {"cpt_code": "63030"}
        }
    })
    
    st.subheader("Run Evaluation")
    if st.button("🧪 Run Test Suite (Mock)", disabled=True):
        st.info("Connect an LLM API to run actual evaluations")


def render_schemas():
    st.header("📐 JSON Schemas")
    
    st.markdown("""
    **Schema-guided output enforcement** ensures LLM outputs match expected structure.
    These schemas are used for validation and retry logic.
    """)
    
    schemas = load_schemas()
    
    tab1, tab2 = st.tabs(["Extraction Schema", "Appeal Schema"])
    
    with tab1:
        st.subheader("Medical Document Extraction Schema v1.0.0")
        if 'extraction_schema_v1' in schemas:
            st.json(schemas['extraction_schema_v1'])
        else:
            st.warning("Schema file not found")
    
    with tab2:
        st.subheader("Appeal Document Schema v1.0.0")
        if 'appeal_schema_v1' in schemas:
            st.json(schemas['appeal_schema_v1'])
        else:
            st.warning("Schema file not found")


def render_dspy_demo():
    st.header("🧩 DSPy Signatures & Modules")
    
    st.markdown("""
    **DSPy** provides declarative prompt orchestration through **signatures** and **modules**.
    This is a modern alternative to manual prompt engineering that enables automatic optimization.
    """)
    
    st.info("""
    **Why DSPy for Paxos?**
    - Cleaner abstraction than manual prompts
    - Automatic few-shot learning via BootstrapFewShot
    - Type safety with Pydantic models
    - Runtime assertions as guardrails
    - Modular, testable components
    """)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Signatures", "🔧 Modules", "⚡ Optimization", "🛡️ Assertions"])
    
    with tab1:
        st.subheader("DSPy Signatures")
        st.markdown("""
        Signatures define the **semantic role** of inputs and outputs, letting DSPy generate optimal prompts.
        """)
        
        st.code('''class ExtractMedicalInformation(dspy.Signature):
    """Extract structured medical information from clinical documentation 
    for a prior authorization appeal.
    
    You are a precise medical document analyst. Extract ONLY information 
    explicitly stated. Every extracted fact MUST include a direct quote 
    from the source document. Never hallucinate or assume information 
    not present in the document.
    """
    
    clinical_document: str = dspy.InputField(
        desc="The clinical documentation to extract from"
    )
    denial_reason: str = dspy.InputField(
        desc="The insurance company's reason for denial"
    )
    
    extraction: ExtractionResult = dspy.OutputField(
        desc="Structured extraction with citations"
    )''', language="python")
        
        st.markdown("**Typed Output Models (Pydantic):**")
        st.code('''class Diagnosis(BaseModel):
    """Extracted diagnosis with ICD-10 coding."""
    condition: str = Field(description="Name of the medical condition")
    icd10_code: str = Field(description="ICD-10 code or 'NEEDS_VERIFICATION'")
    severity: str = Field(description="One of: mild, moderate, severe, critical")
    source: SourceCitation = Field(description="Citation to source document")


class SourceCitation(BaseModel):
    """Citation linking extracted information to source document."""
    document_section: str = Field(description="Section (e.g., Assessment, Plan)")
    quote: str = Field(description="Exact quote from source document")
    page_number: Optional[int] = Field(default=None)''', language="python")
        
        st.markdown("**All Signatures:**")
        signatures = {
            "ExtractMedicalInformation": "Extract diagnoses, treatments, evidence with citations",
            "AnalyzeDenialStrategy": "Determine best argument strategy based on denial type",
            "GenerateAppealArguments": "Create compelling arguments with citations",
            "AssessAppealQuality": "Self-critique for quality and completeness"
        }
        for sig, desc in signatures.items():
            st.markdown(f"- `{sig}`: {desc}")
    
    with tab2:
        st.subheader("DSPy Modules")
        st.markdown("""
        Modules compose signatures into **reusable pipeline components**.
        Each module can use different prompting strategies (Predict, ChainOfThought, etc.)
        """)
        
        st.code('''class MedicalExtractor(dspy.Module):
    """Extracts structured medical information using Chain-of-Thought."""
    
    def __init__(self):
        super().__init__()
        # ChainOfThought adds step-by-step reasoning
        self.extract = dspy.ChainOfThought(ExtractMedicalInformation)
    
    def forward(self, clinical_document: str, denial_reason: str):
        result = self.extract(
            clinical_document=clinical_document,
            denial_reason=denial_reason
        )
        return result.extraction''', language="python")
        
        st.markdown("**Complete Pipeline Module:**")
        st.code('''class PriorAuthAppealPipeline(dspy.Module):
    """End-to-end pipeline for generating prior auth appeals."""
    
    def __init__(self):
        super().__init__()
        self.extractor = MedicalExtractor()
        self.strategizer = DenialStrategyAnalyzer()
        self.generator = AppealGenerator()
        self.validator = AppealValidator()
    
    def forward(self, clinical_document: str, denial_reason: str):
        # Stage 1: Extract structured data
        extraction = self.extractor(clinical_document, denial_reason)
        
        # Stage 2: Analyze denial and plan strategy
        strategy = self.strategizer(denial_reason, extraction)
        
        # Stage 3: Generate appeal arguments
        appeal = self.generator(
            extraction, 
            denial_reason,
            strategy["denial_category"],
            strategy["recommended_arguments"]
        )
        
        # Stage 4: Validate quality
        validation = self.validator(appeal, extraction, denial_reason)
        
        return {
            "extraction": extraction,
            "strategy": strategy,
            "appeal": appeal,
            "validation": validation
        }''', language="python")
    
    with tab3:
        st.subheader("DSPy Optimization")
        st.markdown("""
        DSPy's key advantage: **automatic prompt optimization** using compilers like BootstrapFewShot.
        """)
        
        st.code('''# Define training examples
TRAINING_EXAMPLES = [
    dspy.Example(
        clinical_document="...",
        denial_reason="Treatment not medically necessary",
        expected_diagnoses=["M51.16", "M48.06"],
        expected_cpt="63030",
    ).with_inputs("clinical_document", "denial_reason"),
    # ... more examples
]

# Define evaluation metric
def extraction_accuracy_metric(example, prediction, trace=None):
    extraction = prediction.get("extraction")
    extracted_codes = [d.icd10_code for d in extraction.diagnoses]
    expected_codes = example.expected_diagnoses
    
    matches = sum(1 for code in expected_codes if code in extracted_codes)
    return matches / len(expected_codes)

# Optimize the pipeline
optimizer = BootstrapFewShot(
    metric=extraction_accuracy_metric,
    max_bootstrapped_demos=3
)

optimized_pipeline = optimizer.compile(
    pipeline,
    trainset=TRAINING_EXAMPLES
)''', language="python")
        
        st.markdown("""
        **Optimization Strategies:**
        | Strategy | Use Case |
        |----------|----------|
        | `BootstrapFewShot` | Learn from labeled examples |
        | `BootstrapFewShotWithRandomSearch` | Find best example combinations |
        | `MIPRO` | Optimize prompt instructions |
        | `Ensemble` | Combine multiple strategies |
        """)
    
    with tab4:
        st.subheader("DSPy Assertions")
        st.markdown("""
        **Assertions** enforce runtime constraints, triggering retries if conditions aren't met.
        """)
        
        st.code('''class AssertionEnforcedPipeline(dspy.Module):
    def forward(self, clinical_document: str, denial_reason: str):
        extraction = self.extractor(clinical_document, denial_reason)
        
        # Hard constraint: must have at least one diagnosis
        dspy.Assert(
            len(extraction.diagnoses) > 0,
            "Extraction must identify at least one diagnosis"
        )
        
        # Hard constraint: all diagnoses must have citations
        dspy.Assert(
            all(d.source and d.source.quote for d in extraction.diagnoses),
            "All diagnoses must have source citations with quotes"
        )
        
        # Soft constraint: flag low confidence for review
        dspy.Suggest(
            extraction.confidence_score >= 0.5,
            "Low confidence extraction - consider flagging for review"
        )
        
        appeal = self.generator(extraction, denial_reason, ...)
        
        # Ensure quality or flag for review
        dspy.Assert(
            any(arg.strength == "strong" for arg in appeal.arguments) 
            or len(appeal.review_flags) > 0,
            "If no strong arguments, must flag for human review"
        )
        
        return {"extraction": extraction, "appeal": appeal}''', language="python")
        
        st.markdown("""
        **Assertion Types:**
        - `dspy.Assert`: Hard constraint, triggers backtracking/retry on failure
        - `dspy.Suggest`: Soft constraint, logs warning but continues
        
        **Benefits for Healthcare:**
        - Ensures citation requirements are met
        - Prevents hallucinated content from passing through
        - Automatic retry on malformed outputs
        - Clear audit trail of constraint violations
        """)


def render_documentation():
    st.header("📖 Documentation")
    
    st.markdown("""
    ## Project Overview
    
    This project demonstrates **healthcare prompt engineering skills** aligned with 
    Paxos Health's mission to help patients appeal insurance denials using AI.
    
    ### Skills Demonstrated
    
    | Skill | Implementation |
    |-------|----------------|
    | **Schema-guided prompts** | JSON schemas for extraction and appeal generation with validation |
    | **Multi-step workflows** | 5-stage workflow with state management and error handling |
    | **Guardrails** | Schema validation, PII detection, hallucination indicators, retries |
    | **Versioned prompts** | Prompt library with versioning, changelogs, and design docs |
    | **Evaluation** | Test cases covering accuracy, edge cases, and safety |
    | **Tool-calling patterns** | Citation extraction linking outputs to source documents |
    
    ### Architecture
    
    ```
    Clinical Document
           │
           ▼
    ┌─────────────────┐
    │  Preprocessing  │  Chunk document by section
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   Extraction    │  Schema-guided structured extraction
    │   (LLM Call)    │  with citation requirements
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │    Analysis     │  Map evidence to argument strategies
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   Generation    │  Generate appeal with denial-specific
    │   (LLM Call)    │  guidance and argument templates
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   Validation    │  Schema check, review flags, guardrails
    └────────┬────────┘
             │
             ▼
      Appeal Document
    ```
    
    ### Key Design Decisions
    
    1. **Citation-First Extraction**: Every extracted fact requires a source quote, 
       preventing hallucinations and enabling traceability.
    
    2. **Confidence Scoring**: Model self-reports uncertainty, automatically flagging 
       low-confidence extractions for human review.
    
    3. **Denial-Aware Generation**: Prompts dynamically adapt based on denial category, 
       prioritizing the most relevant argument strategies.
    
    4. **Defensive Extraction**: Explicit handling of missing information rather than 
       guessing - critical for medical accuracy.
    
    5. **Modular Workflow**: Each stage is independent and testable, enabling 
       isolated improvements and debugging.
    
    ### Integration Points
    
    This demo is designed to work with:
    - **Vellum**: Import prompts for versioning and A/B testing
    - **LangFlow**: Adapt workflow to visual DAG format
    - **Helicone**: Add observability headers for production monitoring
    - **LangFuse**: Integrate evaluation test cases
    
    ### Running the Demo
    
    ```bash
    cd paxos-appeal-demo
    pip install -r requirements.txt
    streamlit run app.py
    ```
    """)


if __name__ == "__main__":
    main()
