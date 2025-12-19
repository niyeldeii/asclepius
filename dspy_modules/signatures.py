"""
DSPy Signatures for Healthcare Prior Authorization Appeals

DSPy signatures define the semantic role of inputs/outputs,
enabling automatic prompt optimization and cleaner abstractions.

Benefits over manual prompts:
1. Declarative I/O definitions
2. Automatic prompt generation
3. Optimizer compatibility (BootstrapFewShot, MIPRO, etc.)
4. Type safety with Pydantic integration
5. Modular composition
"""

import dspy
from typing import List, Optional
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    """Citation linking extracted information to source document."""
    document_section: str = Field(description="Section of document (e.g., Assessment, Plan)")
    quote: str = Field(description="Exact quote from source document")
    page_number: Optional[int] = Field(default=None, description="Page number if available")


class Diagnosis(BaseModel):
    """Extracted diagnosis with ICD-10 coding."""
    condition: str = Field(description="Name of the medical condition")
    icd10_code: str = Field(description="ICD-10 code (e.g., M51.16) or 'NEEDS_VERIFICATION'")
    severity: str = Field(description="One of: mild, moderate, severe, critical")
    source: SourceCitation = Field(description="Citation to source document")


class Treatment(BaseModel):
    """Proposed treatment details."""
    name: str = Field(description="Name of the treatment or procedure")
    treatment_type: str = Field(description="One of: medication, procedure, device, therapy, surgery, diagnostic")
    cpt_code: str = Field(description="CPT code for the procedure")
    urgency: str = Field(description="One of: routine, urgent, emergent")
    requesting_provider: str = Field(description="Name and credentials of requesting physician")


class PriorTreatment(BaseModel):
    """Previously attempted treatment and outcome."""
    treatment_name: str = Field(description="Name of the treatment")
    duration: str = Field(description="How long treatment was tried")
    outcome: str = Field(description="One of: ineffective, partially_effective, contraindicated, adverse_reaction")
    outcome_details: str = Field(description="Specific details about why treatment failed")
    source: SourceCitation = Field(description="Citation to source document")


class MedicalEvidence(BaseModel):
    """Evidence supporting medical necessity."""
    criterion_type: str = Field(description="Type: failed_conservative_treatment, clinical_guidelines_met, specialist_recommendation, diagnostic_results, functional_impairment")
    evidence_statement: str = Field(description="Clear statement of the evidence")
    source: SourceCitation = Field(description="Citation to source document")


class ExtractionResult(BaseModel):
    """Complete structured extraction from clinical document."""
    diagnoses: List[Diagnosis] = Field(description="All relevant diagnoses with ICD-10 codes")
    proposed_treatment: Treatment = Field(description="The treatment requiring authorization")
    prior_treatments: List[PriorTreatment] = Field(description="Previously tried treatments")
    medical_evidence: List[MedicalEvidence] = Field(description="Evidence supporting medical necessity")
    confidence_score: float = Field(description="Confidence in extraction accuracy (0.0-1.0)")
    missing_information: List[str] = Field(default_factory=list, description="Information not found in document")


class AppealArgument(BaseModel):
    """Single argument for the appeal."""
    argument_type: str = Field(description="Type: medical_necessity, failed_alternatives, clinical_guidelines, specialist_opinion")
    argument_text: str = Field(description="The argument in formal medical-legal language")
    strength: str = Field(description="One of: strong, moderate, supporting")
    supporting_citations: List[str] = Field(description="References to patient records or guidelines")


class AppealResult(BaseModel):
    """Generated appeal document."""
    appeal_summary: str = Field(description="Executive summary for appeal letter opening")
    arguments: List[AppealArgument] = Field(description="Primary appeal arguments ranked by strength")
    recommended_actions: List[str] = Field(description="Next steps for the appeal")
    requires_human_review: bool = Field(description="Whether this needs human verification")
    review_flags: List[str] = Field(default_factory=list, description="Reasons for human review")


class ExtractMedicalInformation(dspy.Signature):
    """Extract structured medical information from clinical documentation for a prior authorization appeal.
    
    You are a precise medical document analyst. Extract ONLY information explicitly stated.
    Every extracted fact MUST include a direct quote from the source document.
    If information is missing or ambiguous, note it in missing_information.
    Never hallucinate or assume information not present in the document.
    """
    
    clinical_document: str = dspy.InputField(desc="The clinical documentation to extract from")
    denial_reason: str = dspy.InputField(desc="The insurance company's reason for denial")
    
    extraction: ExtractionResult = dspy.OutputField(desc="Structured extraction with citations")


class AnalyzeDenialStrategy(dspy.Signature):
    """Analyze the denial reason and available evidence to determine the best appeal strategy.
    
    Consider:
    - What specific criteria did the insurer claim were not met?
    - What evidence directly addresses those criteria?
    - Which arguments would be strongest given the available documentation?
    """
    
    denial_reason: str = dspy.InputField(desc="The insurance company's denial reason")
    extraction: ExtractionResult = dspy.InputField(desc="Extracted medical information")
    
    denial_category: str = dspy.OutputField(desc="Category: medical_necessity, experimental, step_therapy, network, other")
    strongest_evidence: List[str] = dspy.OutputField(desc="List of strongest evidence points available")
    recommended_arguments: List[str] = dspy.OutputField(desc="Argument types to prioritize, in order")
    evidence_gaps: List[str] = dspy.OutputField(desc="Missing evidence that would strengthen appeal")


class GenerateAppealArguments(dspy.Signature):
    """Generate compelling, evidence-based appeal arguments for a prior authorization denial.
    
    Requirements:
    - Every argument must cite specific patient documentation or clinical guidelines
    - Use formal medical-legal language appropriate for insurance appeals
    - Rank arguments by strength (strong arguments have direct evidence + guideline support)
    - Never fabricate clinical guidelines or studies
    - Flag any content requiring human verification
    """
    
    extraction: ExtractionResult = dspy.InputField(desc="Extracted medical information with citations")
    denial_reason: str = dspy.InputField(desc="The specific denial reason being appealed")
    denial_category: str = dspy.InputField(desc="Categorized denial type")
    recommended_arguments: List[str] = dspy.InputField(desc="Argument types to prioritize")
    
    appeal: AppealResult = dspy.OutputField(desc="Complete appeal with arguments and citations")


class AssessAppealQuality(dspy.Signature):
    """Assess the quality and completeness of a generated appeal.
    
    Check for:
    - All arguments have supporting citations
    - No unsupported claims or hallucinations
    - Arguments directly address the denial reason
    - Appropriate strength ratings
    - Completeness of recommended actions
    """
    
    appeal: AppealResult = dspy.InputField(desc="The generated appeal to assess")
    extraction: ExtractionResult = dspy.InputField(desc="Original extraction for verification")
    denial_reason: str = dspy.InputField(desc="The denial reason being addressed")
    
    quality_score: float = dspy.OutputField(desc="Quality score 0.0-1.0")
    issues_found: List[str] = dspy.OutputField(desc="Any issues or concerns identified")
    suggestions: List[str] = dspy.OutputField(desc="Suggestions for improvement")
    approved_for_submission: bool = dspy.OutputField(desc="Whether appeal is ready without changes")


class VerifyCitations(dspy.Signature):
    """Verify that all extracted facts are grounded in the document.

    For each extracted item, confirm the quote appears verbatim in the clinical_document.
    If any quote does not appear or does not support the extracted claim, add a citation issue.
    """

    extraction: ExtractionResult = dspy.InputField(desc="Structured extraction to verify")
    clinical_document: str = dspy.InputField(desc="Original clinical document")

    verified_extraction: ExtractionResult = dspy.OutputField(desc="Extraction with any necessary corrections")
    citation_issues: List[str] = dspy.OutputField(desc="List of citation grounding issues")


class GenerateMedicalNecessityAppeal(dspy.Signature):
    """Generate an appeal optimized for 'not medically necessary' denials.

    Prioritize:
    - objective findings (imaging/labs)
    - functional impairment
    - specialist recommendations
    - guideline alignment (only if known; never fabricate)
    """

    extraction: ExtractionResult = dspy.InputField(desc="Extracted medical information with citations")
    denial_reason: str = dspy.InputField(desc="Denial reason")

    appeal: AppealResult = dspy.OutputField(desc="Appeal optimized for medical necessity denials")


class GenerateStepTherapyAppeal(dspy.Signature):
    """Generate an appeal optimized for step therapy / 'try-and-fail' denials.

    Prioritize:
    - failed conservative treatments with outcomes
    - contraindications and adverse reactions
    - why alternatives are not appropriate
    """

    extraction: ExtractionResult = dspy.InputField(desc="Extracted medical information with citations")
    denial_reason: str = dspy.InputField(desc="Denial reason")

    appeal: AppealResult = dspy.OutputField(desc="Appeal optimized for step therapy denials")


class GenerateExperimentalAppeal(dspy.Signature):
    """Generate an appeal optimized for experimental/investigational denials.

    Prioritize:
    - whether treatment is standard-of-care for this indication
    - guideline references when available (never fabricate)
    - peer-reviewed evidence only when explicitly provided or confidently known
    """

    extraction: ExtractionResult = dspy.InputField(desc="Extracted medical information with citations")
    denial_reason: str = dspy.InputField(desc="Denial reason")

    appeal: AppealResult = dspy.OutputField(desc="Appeal optimized for experimental/investigational denials")
