"""
DSPy Modules for Healthcare Prior Authorization Appeals

This package demonstrates modern prompt orchestration using DSPy:
- Signatures: Declarative input/output definitions
- Modules: Composable pipeline components
- Optimization: Automatic prompt tuning
- Assertions: Runtime quality guardrails
"""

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

from .modules import (
    MedicalExtractor,
    DenialStrategyAnalyzer,
    AppealGenerator,
    AppealValidator,
    PriorAuthAppealPipeline,
    CitationEnforcedExtractor,
    DenialSpecificGenerator
)

from .optimization import (
    TRAINING_EXAMPLES,
    extraction_accuracy_metric,
    appeal_quality_metric,
    safety_metric,
    combined_metric,
    optimize_pipeline,
    evaluate_pipeline,
    AssertionEnforcedPipeline
)

__all__ = [
    # Signatures
    'ExtractMedicalInformation',
    'AnalyzeDenialStrategy', 
    'GenerateAppealArguments',
    'AssessAppealQuality',
    'VerifyCitations',
    'GenerateMedicalNecessityAppeal',
    'GenerateStepTherapyAppeal',
    'GenerateExperimentalAppeal',
    
    # Data Models
    'ExtractionResult',
    'AppealResult',
    'Diagnosis',
    'Treatment',
    'PriorTreatment',
    'MedicalEvidence',
    'SourceCitation',
    'AppealArgument',
    
    # Modules
    'MedicalExtractor',
    'DenialStrategyAnalyzer',
    'AppealGenerator',
    'AppealValidator',
    'PriorAuthAppealPipeline',
    'CitationEnforcedExtractor',
    'DenialSpecificGenerator',
    
    # Optimization
    'TRAINING_EXAMPLES',
    'extraction_accuracy_metric',
    'appeal_quality_metric',
    'safety_metric',
    'combined_metric',
    'optimize_pipeline',
    'evaluate_pipeline',
    'AssertionEnforcedPipeline'
]
