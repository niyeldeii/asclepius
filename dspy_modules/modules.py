"""
DSPy Modules for Prior Authorization Appeal Pipeline

This implements a multi-stage pipeline using DSPy's module system:
1. Extraction Module - ChainOfThought reasoning for accurate extraction
2. Strategy Module - Analyze denial and plan arguments
3. Generation Module - Generate appeal with citations
4. Validation Module - Quality check before submission

DSPy modules enable:
- Automatic prompt optimization via compilers
- Few-shot learning with BootstrapFewShot
- Modular, testable components
- Clean separation of concerns
"""

import dspy
from typing import List, Optional, Dict, Any
from pydantic import BaseModel

from .signatures import (
    ExtractMedicalInformation,
    AnalyzeDenialStrategy,
    GenerateAppealArguments,
    AssessAppealQuality,
    VerifyCitations,
    GenerateMedicalNecessityAppeal,
    GenerateStepTherapyAppeal,
    GenerateExperimentalAppeal,
    ExtractionResult,
    AppealResult,
    Diagnosis,
    Treatment,
    PriorTreatment,
    MedicalEvidence,
    SourceCitation,
    AppealArgument
)


class MedicalExtractor(dspy.Module):
    """
    Extracts structured medical information using Chain-of-Thought reasoning.
    
    CoT helps the model:
    1. Systematically scan the document
    2. Identify relevant sections
    3. Extract with explicit reasoning about what's stated vs. implied
    4. Self-check for hallucinations
    """
    
    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractMedicalInformation)
    
    def forward(self, clinical_document: str, denial_reason: str) -> ExtractionResult:
        result = self.extract(
            clinical_document=clinical_document,
            denial_reason=denial_reason
        )
        return result.extraction


class DenialStrategyAnalyzer(dspy.Module):
    """
    Analyzes the denial and plans the appeal strategy.
    
    Uses the extraction results to determine:
    - What category of denial this is
    - What evidence we have to counter it
    - What arguments will be most effective
    - What gaps exist in our documentation
    """
    
    def __init__(self):
        super().__init__()
        self.analyze = dspy.ChainOfThought(AnalyzeDenialStrategy)
    
    def forward(self, denial_reason: str, extraction: ExtractionResult) -> Dict[str, Any]:
        result = self.analyze(
            denial_reason=denial_reason,
            extraction=extraction
        )
        return {
            "denial_category": result.denial_category,
            "strongest_evidence": result.strongest_evidence,
            "recommended_arguments": result.recommended_arguments,
            "evidence_gaps": result.evidence_gaps
        }


class AppealGenerator(dspy.Module):
    """
    Generates the appeal arguments based on extraction and strategy.
    
    Ensures:
    - All arguments cite specific evidence
    - Arguments directly address denial reason
    - Proper strength ranking
    - Human review flags for uncertain content
    """
    
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(GenerateAppealArguments)
    
    def forward(
        self,
        extraction: ExtractionResult,
        denial_reason: str,
        denial_category: str,
        recommended_arguments: List[str]
    ) -> AppealResult:
        result = self.generate(
            extraction=extraction,
            denial_reason=denial_reason,
            denial_category=denial_category,
            recommended_arguments=recommended_arguments
        )
        return result.appeal


class AppealValidator(dspy.Module):
    """
    Validates the generated appeal for quality and completeness.
    
    Acts as a self-critique step to catch:
    - Unsupported claims
    - Missing citations
    - Hallucinated guidelines
    - Incomplete arguments
    """
    
    def __init__(self):
        super().__init__()
        self.assess = dspy.Predict(AssessAppealQuality)
    
    def forward(
        self,
        appeal: AppealResult,
        extraction: ExtractionResult,
        denial_reason: str
    ) -> Dict[str, Any]:
        result = self.assess(
            appeal=appeal,
            extraction=extraction,
            denial_reason=denial_reason
        )
        return {
            "quality_score": result.quality_score,
            "issues_found": result.issues_found,
            "suggestions": result.suggestions,
            "approved": result.approved_for_submission
        }


class PriorAuthAppealPipeline(dspy.Module):
    """
    Complete end-to-end pipeline for generating prior authorization appeals.
    
    Pipeline stages:
    1. Extract: Pull structured data from clinical document
    2. Strategize: Analyze denial and plan arguments
    3. Generate: Create appeal arguments with citations
    4. Validate: Quality check the output
    
    This module can be optimized using DSPy compilers:
    - BootstrapFewShot: Learn from examples
    - MIPRO: Optimize prompts automatically
    - BootstrapFewShotWithRandomSearch: Find best examples
    """
    
    def __init__(self, include_validation: bool = True):
        super().__init__()
        self.extractor = MedicalExtractor()
        self.strategizer = DenialStrategyAnalyzer()
        self.generator = AppealGenerator()
        self.include_validation = include_validation
        if include_validation:
            self.validator = AppealValidator()
    
    def forward(
        self,
        clinical_document: str,
        denial_reason: str,
        insurance_type: str = "Commercial"
    ) -> Dict[str, Any]:
        """
        Run the complete appeal generation pipeline.
        
        Args:
            clinical_document: Raw clinical documentation
            denial_reason: Insurance company's denial reason
            insurance_type: Type of insurance plan
            
        Returns:
            Dictionary with extraction, strategy, appeal, and validation results
        """
        extraction = self.extractor(
            clinical_document=clinical_document,
            denial_reason=denial_reason
        )
        
        strategy = self.strategizer(
            denial_reason=denial_reason,
            extraction=extraction
        )
        
        appeal = self.generator(
            extraction=extraction,
            denial_reason=denial_reason,
            denial_category=strategy["denial_category"],
            recommended_arguments=strategy["recommended_arguments"]
        )
        
        result = {
            "extraction": extraction,
            "strategy": strategy,
            "appeal": appeal,
            "metadata": {
                "insurance_type": insurance_type,
                "pipeline_version": "1.0.0"
            }
        }
        
        if self.include_validation:
            validation = self.validator(
                appeal=appeal,
                extraction=extraction,
                denial_reason=denial_reason
            )
            result["validation"] = validation
            result["requires_human_review"] = not validation["approved"] or len(validation["issues_found"]) > 0
        
        return result


class CitationEnforcedExtractor(dspy.Module):
    """
    Extraction module with explicit citation enforcement.
    
    Uses a two-stage approach:
    1. Initial extraction with CoT
    2. Citation verification pass
    
    This ensures every extracted fact is grounded in the document.
    """
    
    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractMedicalInformation)
        self.verify_citations = dspy.ChainOfThought(VerifyCitations)
    
    def forward(self, clinical_document: str, denial_reason: str) -> Dict[str, Any]:
        initial = self.extract(
            clinical_document=clinical_document,
            denial_reason=denial_reason
        )
        
        verification = self.verify_citations(
            extraction=initial.extraction,
            clinical_document=clinical_document
        )
        
        return {
            "extraction": verification.verified_extraction,
            "citation_issues": verification.citation_issues,
            "all_citations_verified": len(verification.citation_issues) == 0
        }


class DenialSpecificGenerator(dspy.Module):
    """
    Appeal generator with denial-specific prompt routing.
    
    Different denial types require different argumentation strategies:
    - Medical necessity: Focus on clinical evidence and guidelines
    - Step therapy: Emphasize failed treatments and contraindications
    - Experimental: Cite FDA approvals and peer-reviewed evidence
    """
    
    def __init__(self):
        super().__init__()
        
        self.medical_necessity_gen = dspy.ChainOfThought(GenerateMedicalNecessityAppeal)
        self.step_therapy_gen = dspy.ChainOfThought(GenerateStepTherapyAppeal)
        self.experimental_gen = dspy.ChainOfThought(GenerateExperimentalAppeal)
        self.general_gen = dspy.ChainOfThought(GenerateAppealArguments)
    
    def forward(
        self,
        extraction: ExtractionResult,
        denial_reason: str,
        denial_category: str
    ) -> AppealResult:
        if denial_category == "medical_necessity":
            result = self.medical_necessity_gen(
                extraction=extraction,
                denial_reason=denial_reason
            )
        elif denial_category == "step_therapy":
            result = self.step_therapy_gen(
                extraction=extraction,
                denial_reason=denial_reason
            )
        elif denial_category == "experimental":
            result = self.experimental_gen(
                extraction=extraction,
                denial_reason=denial_reason
            )
        else:
            result = self.general_gen(
                extraction=extraction,
                denial_reason=denial_reason,
                denial_category=denial_category,
                recommended_arguments=["medical_necessity", "clinical_guidelines"]
            )

        return result.appeal

        return result.appeal
