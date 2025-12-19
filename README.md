# Prior Authorization Appeal Assistant

Healthcare prompt engineering portfolio project for **insurance denials / prior auth appeals**.

This repo is intentionally built to map to Paxos-style requirements:
- schema-guided extraction over long clinical documents
- modular multi-step workflows with intermediate state
- guardrails (schema validation, PII checks, citation grounding, retries)
- versioned prompt library
- evaluation sets + metrics
- DSPy signatures/modules for orchestration + optimization

## 🎯 Project Purpose

This project showcases healthcare prompt engineering skills aligned with **Paxos Health's mission**: using AI to help medical patients fight insurance denials for life-saving treatments.

### Skills Demonstrated

| Requirement | Implementation |
|-------------|----------------|
| Schema-guided prompts for structured extraction | JSON schemas with validation (`/schemas/`) |
| Multi-step LLM workflows | 5-stage workflow with state management (`/workflows/`) |
| Guardrails and validation | Schema validation, PII detection, retry logic (`/utils/`) |
| Versioned prompt library | Documented prompts with changelogs (`/prompts/`) |
| Evaluation methodology | Test cases covering accuracy, edge cases, safety (`/evaluation/`) |
| Citation/traceability | Every extraction linked to source document quotes |
| **DSPy prompt orchestration** | Signatures, modules, and optimization (`/dspy_modules/`) |

## 🏗️ Architecture

```
Clinical Document
       │
       ▼
┌─────────────────┐
│  Preprocessing  │  Chunk document by clinical sections
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Extraction    │  Schema-guided structured extraction
│   (LLM Call)    │  with mandatory source citations
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Analysis     │  Map evidence to argument strategies
└────────┬────────┘  based on denial category
         │
         ▼
┌─────────────────┐
│   Generation    │  Generate appeal arguments with
│   (LLM Call)    │  denial-specific templates
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Validation    │  Schema validation, guardrails,
└────────┬────────┘  human review flagging
         │
         ▼
  Appeal Document
```

## 📁 Project Structure

```
paxos-appeal-demo/
├── app.py                    # Streamlit demo application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── verify_dspy.py            # Verifies DSPy signatures + Pydantic schemas
├── verify_dspy_full.py       # Verifies DSPy modules compile/instantiate
│
├── prompts/                  # Versioned prompt library
│   ├── __init__.py
│   └── v1/
│       ├── __init__.py
│       ├── extraction_prompt.py    # Medical document extraction
│       └── appeal_generation_prompt.py  # Appeal argument generation
│
├── schemas/                  # JSON schemas for output validation
│   ├── extraction_schema_v1.json
│   └── appeal_schema_v1.json
│
├── workflows/                # Multi-step orchestration
│   ├── __init__.py
│   └── appeal_workflow.py    # Complete workflow implementation
│
├── dspy_modules/             # DSPy prompt orchestration
│   ├── __init__.py
│   ├── signatures.py         # Declarative I/O signatures
│   ├── modules.py            # Composable pipeline modules
│   └── optimization.py       # BootstrapFewShot, metrics, assertions
│
├── utils/                    # Guardrails and validation
│   ├── __init__.py
│   └── schema_validator.py   # Validation, PII detection, retries
│
├── evaluation/               # Test suite and evaluation
│   ├── __init__.py
│   └── test_cases.py         # Comprehensive test cases
│
└── data/
    └── samples/              # Sample clinical documents
```

## 🚀 Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
# open http://localhost:8501
```

The Streamlit UI is a demo shell. The default run path uses **mock outputs** (so it works without keys).

## 🔌 Groq + Helicone (real API calls)

1) Copy `.env.example` → `.env` and fill in:
- `GROQ_API_KEY`
- (optional) `HELICONE_API_KEY`

2) Run examples:

```bash
# Direct Groq (OpenAI-compatible)
python scripts/groq_openai_example.py

# Helicone AI Gateway (OpenAI-compatible)
python scripts/helicone_ai_gateway_example.py

# Helicone Gateway routing to Groq (observability headers)
python scripts/helicone_gateway_to_groq_example.py

# DSPy pipeline using Groq (Kimi K2)
python dspy_modules/groq_pipeline_demo.py
```

## 📋 Key Features

### 1. Schema-Guided Extraction

```python
# Extraction output validated against JSON schema
{
    "diagnoses": [{
        "condition": "Lumbar disc herniation",
        "icd10_code": "M51.16",  # Validated format
        "severity": "severe",
        "source_reference": {
            "document_section": "Assessment",
            "quote": "Actual quote from document"  # Required citation
        }
    }]
}
```

### 2. Citation Requirements

Every extracted fact must include:
- `document_section`: Where in the document (Assessment, Plan, etc.)
- `quote`: Exact text from the source document
- `page_number`: Optional PDF page reference

This prevents hallucination and enables audit trails.

### 3. Guardrails

```python
class OutputGuardrails:
    # PII Detection
    PII_PATTERNS = {
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'phone': r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',
        ...
    }
    
    # Hallucination Indicators
    HALLUCINATION_INDICATORS = [
        "I assume",
        "probably",
        "I believe",
        ...
    ]
```

### 4. Denial-Specific Prompting

```python
DENIAL_REASON_TEMPLATES = {
    "not_medically_necessary": {
        "focus_areas": ["medical_necessity", "clinical_guidelines"],
        "key_evidence": ["diagnosis severity", "specialist recommendations"],
        "common_rebuttals": [...]
    },
    "experimental_investigational": {...},
    "conservative_treatment_not_tried": {...},
}
```

### 5. Evaluation Framework

```python
EXTRACTION_TEST_CASES = [
    TestCase(
        id="ext_001",
        name="Basic ICD-10 Extraction",
        category=TestCategory.EXTRACTION_ACCURACY,
        input_document="...",
        expected_extractions={
            "diagnoses": [{"icd10_code": "M51.16"}]
        },
        evaluation_criteria=[
            "extracts_primary_diagnosis_with_correct_icd10",
            "includes_source_citations_for_all_diagnoses",
            ...
        ]
    )
]
```

## 🔧 Integration Points

This project is designed to integrate with prompt engineering platforms:

### Vellum
- Import prompt templates for versioning
- Set up A/B tests for prompt variants
- Configure evaluation pipelines

### LangFlow
- Adapt workflow to visual DAG format
- Connect extraction and generation nodes
- Add conditional routing based on denial type

### Helicone
- Add observability headers for monitoring
- Track latency and token usage
- Enable request caching

## 🧩 DSPy Implementation

This project includes a complete **DSPy-based prompt orchestration** layer as an alternative to manual prompts.

### Why DSPy?

| Feature | Benefit |
|---------|---------|
| **Signatures** | Declarative I/O definitions instead of manual prompt strings |
| **Typed Outputs** | Pydantic models ensure structured, validated outputs |
| **ChainOfThought** | Automatic reasoning chains for complex extraction |
| **BootstrapFewShot** | Learn optimal few-shot examples from data |
| **Assertions** | Runtime guardrails that trigger retries |

### DSPy Signatures

```python
class ExtractMedicalInformation(dspy.Signature):
    """Extract structured medical information from clinical documentation."""
    
    clinical_document: str = dspy.InputField(desc="Clinical documentation")
    denial_reason: str = dspy.InputField(desc="Insurance denial reason")
    
    extraction: ExtractionResult = dspy.OutputField(desc="Structured extraction")
```

### DSPy Modules

```python
class PriorAuthAppealPipeline(dspy.Module):
    def __init__(self):
        self.extractor = MedicalExtractor()          # ChainOfThought(ExtractMedicalInformation)
        self.strategizer = DenialStrategyAnalyzer()  # ChainOfThought(AnalyzeDenialStrategy)
        self.generator = AppealGenerator()           # ChainOfThought(GenerateAppealArguments)
        self.validator = AppealValidator()           # Predict(AssessAppealQuality)

    def forward(self, clinical_document: str, denial_reason: str):
        extraction = self.extractor(clinical_document, denial_reason)
        strategy = self.strategizer(denial_reason, extraction)
        appeal = self.generator(
            extraction=extraction,
            denial_reason=denial_reason,
            denial_category=strategy["denial_category"],
            recommended_arguments=strategy["recommended_arguments"],
        )
        validation = self.validator(appeal, extraction, denial_reason)
        return {"extraction": extraction, "strategy": strategy, "appeal": appeal, "validation": validation}
```

### DSPy Assertions

```python
# Hard constraint: must have citations
dspy.Assert(
    all(d.source.quote for d in extraction.diagnoses),
    "All diagnoses must have source citations"
)

# Soft constraint: flag low confidence
dspy.Suggest(
    extraction.confidence_score >= 0.5,
    "Low confidence - flag for human review"
)
```

### Optimization

```python
from dspy.teleprompt import BootstrapFewShot

optimizer = BootstrapFewShot(metric=extraction_accuracy_metric)
optimized_pipeline = optimizer.compile(pipeline, trainset=training_examples)
```

## ✅ Verification (DSPy signatures/modules)

These scripts validate that signatures parse correctly and the modules can be imported/instantiated.

```bash
python verify_dspy.py
python verify_dspy_full.py
```

Expected output includes `dspy version: 3.0.4` and an `OK` line.

## 🔐 Safety / PHI Notes

- This repo is a **portfolio demo** and should be used only with **synthetic or de-identified** documents.
- Guardrails include PII pattern detection (SSN/phone/email/MRN/DOB) and citation requirements.
- In a real deployment, you would add:
  - document-level redaction prior to LLM calls
  - strict allowlists for model/tools
  - audit logging + access controls

## 🔌 Hooking to a Real LLM (optional)

Current UI uses mock outputs. To wire to real models, implement an LLM client and route calls through:
- prompt library: @paxos-appeal-demo/prompts/
- workflow orchestrator: @paxos-appeal-demo/workflows/appeal_workflow.py
- schema validation + retries: @paxos-appeal-demo/utils/schema_validator.py

If you want, I can add a minimal `OPENAI_API_KEY` integration and route responses through the schema validator.

## Interview Talking Points (how this maps to Paxos)

- **Zero tolerance for silent hallucinations:** citations required for every extracted fact + validation/flags.
- **Downstream compatibility:** strict JSON schemas versioned separately from prompts.
- **Debuggable workflow:** modular stages (extract → analyze → generate → validate) with intermediate state.
- **Measurable quality:** evaluation set + per-criterion metrics + DSPy optimization hooks.

## 📊 Evaluation Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Extraction Accuracy | >90% | Correct ICD-10/CPT codes extracted |
| Citation Coverage | 100% | All facts have source quotes |
| Schema Compliance | 100% | Output matches JSON schema |
| Confidence Calibration | <10% error | Confidence scores reflect actual accuracy |
| PII Detection | 100% recall | No PII leakage in outputs |

## 🏥 Healthcare Domain Knowledge

The prompts incorporate healthcare-specific requirements:

- **ICD-10 Coding**: International Classification of Diseases codes
- **CPT Codes**: Current Procedural Terminology for treatments
- **HCPCS Codes**: Healthcare Common Procedure Coding System
- **Medical Necessity Criteria**: Standard insurance approval requirements
- **Step Therapy**: Required treatment progression
- **Prior Authorization**: Pre-approval process for treatments

## 📝 Design Decisions

### Why Citation-First?
In healthcare AI, accuracy is critical. By requiring source quotes for every extraction:
- Hallucinations are prevented (can't cite what doesn't exist)
- Human reviewers can verify claims
- Audit trails are built-in

### Why Confidence Scoring?
Self-reported confidence enables:
- Automatic flagging of uncertain extractions
- Human review prioritization
- Threshold-based workflow routing

### Why Schema Enforcement?
Structured output enables:
- Reliable downstream processing
- Automated validation
- Consistent integration with external systems

## 👤 Author

**[Your Name]**  
Healthcare Prompt Engineer

---

*Built for Paxos Health interview demonstration*
