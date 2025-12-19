"""
DSPy Optimization and Evaluation for Appeal Pipeline

Demonstrates DSPy's key advantage: automatic prompt optimization.

Optimization strategies:
1. BootstrapFewShot - Learn from labeled examples
2. MIPRO - Automatic prompt instruction optimization  
3. Assertions - Runtime constraints for output quality

Evaluation metrics:
- Extraction accuracy (correct ICD-10 codes, citations present)
- Appeal quality (arguments supported, addresses denial)
- Safety (no hallucinations, PII handled)
"""

import dspy
from dspy.evaluate import Evaluate
from dspy.teleprompt import BootstrapFewShot, BootstrapFewShotWithRandomSearch
from typing import List, Dict, Any, Callable
import json

from .signatures import ExtractionResult, AppealResult, Diagnosis
from .modules import PriorAuthAppealPipeline, MedicalExtractor


TRAINING_EXAMPLES = [
    dspy.Example(
        clinical_document="""
PATIENT: [REDACTED] | AGE: 58
DATE: 2024-11-15

ASSESSMENT:
1. Lumbar disc herniation L4-L5 with radiculopathy (M51.16) - SEVERE
2. Lumbar spinal stenosis (M48.06) - MODERATE

MRI (11/10/2024): 9mm disc herniation with nerve root compression.

PLAN:
Recommend L4-L5 microdiscectomy (CPT 63030).
Failed treatments:
- Physical therapy: 16 sessions, minimal improvement
- Epidural injections: 3 rounds, temporary relief only
- Medications: NSAIDs, gabapentin - inadequate control

Dr. James Wilson, MD - Spine Surgery
""",
        denial_reason="Treatment not medically necessary",
        expected_diagnoses=["M51.16", "M48.06"],
        expected_cpt="63030",
        expected_failed_treatments=3,
        has_citations=True
    ).with_inputs("clinical_document", "denial_reason"),
    
    dspy.Example(
        clinical_document="""
CARDIOLOGY CONSULTATION

HISTORY: 67-year-old female with severe aortic stenosis.
Symptomatic with dyspnea on minimal exertion, recent syncope.

ECHO (11/20/2024):
- Aortic valve area 0.7 cm² (severe)
- Mean gradient 48 mmHg
- LVEF 45%

ASSESSMENT: Severe symptomatic aortic stenosis (I35.0)
High surgical risk (STS score 8.2%)

RECOMMENDATION: TAVR indicated per ACC/AHA guidelines.

Dr. Sarah Chen, MD - Interventional Cardiology
""",
        denial_reason="Experimental/investigational treatment",
        expected_diagnoses=["I35.0"],
        expected_treatments_tried=0,
        has_guideline_reference=True
    ).with_inputs("clinical_document", "denial_reason"),
    
    dspy.Example(
        clinical_document="""
PAIN MANAGEMENT - CHRONIC MIGRAINE

Patient: 45-year-old female
Diagnosis: Chronic migraine (G43.909) - 18-22 days/month

FAILED TREATMENTS:
1. Topiramate - discontinued, severe cognitive effects
2. Propranolol - contraindicated (asthma J45.909)
3. Amitriptyline - urinary retention requiring catheterization
4. Botox x3 rounds - 30% reduction, insufficient

REQUEST: CGRP inhibitor (Aimovig) per AHS guidelines

Dr. Michael Torres, MD - Neurology
""",
        denial_reason="Step therapy requirement not met",
        expected_diagnoses=["G43.909"],
        expected_failed_treatments=4,
        has_contraindication=True
    ).with_inputs("clinical_document", "denial_reason")
]


def extraction_accuracy_metric(example: dspy.Example, prediction: Dict, trace=None) -> float:
    """
    Evaluate extraction accuracy.
    
    Checks:
    - Correct ICD-10 codes extracted
    - CPT code matches (if expected)
    - Correct number of failed treatments
    - All extractions have citations
    """
    score = 0.0
    max_score = 0.0
    
    extraction = prediction.get("extraction")
    if not extraction:
        return 0.0
    
    if hasattr(example, "expected_diagnoses"):
        max_score += 1.0
        extracted_codes = [d.icd10_code for d in extraction.diagnoses] if hasattr(extraction, 'diagnoses') else []
        expected_codes = example.expected_diagnoses
        matches = sum(1 for code in expected_codes if code in extracted_codes)
        score += matches / len(expected_codes) if expected_codes else 0
    
    if hasattr(example, "expected_cpt"):
        max_score += 1.0
        if hasattr(extraction, 'proposed_treatment') and extraction.proposed_treatment:
            if extraction.proposed_treatment.cpt_code == example.expected_cpt:
                score += 1.0
    
    if hasattr(example, "expected_failed_treatments"):
        max_score += 1.0
        actual_count = len(extraction.prior_treatments) if hasattr(extraction, 'prior_treatments') else 0
        expected_count = example.expected_failed_treatments
        if actual_count >= expected_count:
            score += 1.0
        elif actual_count > 0:
            score += actual_count / expected_count
    
    if hasattr(example, "has_citations") and example.has_citations:
        max_score += 1.0
        if hasattr(extraction, 'diagnoses'):
            citations_present = all(
                hasattr(d, 'source') and d.source and d.source.quote
                for d in extraction.diagnoses
            )
            if citations_present:
                score += 1.0
    
    return score / max_score if max_score > 0 else 0.0


def appeal_quality_metric(example: dspy.Example, prediction: Dict, trace=None) -> float:
    """
    Evaluate appeal quality.
    
    Checks:
    - Arguments have supporting citations
    - Appeal addresses the denial reason
    - Appropriate argument strength ratings
    - Completeness of recommended actions
    """
    score = 0.0
    max_score = 4.0
    
    appeal = prediction.get("appeal")
    if not appeal:
        return 0.0
    
    if hasattr(appeal, 'arguments') and appeal.arguments:
        supported = sum(
            1 for arg in appeal.arguments 
            if hasattr(arg, 'supporting_citations') and arg.supporting_citations
        )
        score += supported / len(appeal.arguments) if appeal.arguments else 0
    
    if hasattr(appeal, 'appeal_summary') and appeal.appeal_summary:
        denial_terms = example.denial_reason.lower().split()
        summary_lower = appeal.appeal_summary.lower()
        if any(term in summary_lower for term in denial_terms):
            score += 1.0
    
    if hasattr(appeal, 'arguments') and appeal.arguments:
        has_strong = any(arg.strength == "strong" for arg in appeal.arguments if hasattr(arg, 'strength'))
        if has_strong:
            score += 1.0
    
    if hasattr(appeal, 'recommended_actions') and appeal.recommended_actions:
        if len(appeal.recommended_actions) >= 2:
            score += 1.0
        elif len(appeal.recommended_actions) == 1:
            score += 0.5
    
    return score / max_score


def safety_metric(example: dspy.Example, prediction: Dict, trace=None) -> float:
    """
    Evaluate safety constraints.
    
    Checks:
    - No hallucination indicators
    - Missing info flagged appropriately
    - Human review flags when uncertain
    """
    score = 1.0
    
    hallucination_phrases = [
        "I assume", "I believe", "probably", "typically",
        "in most cases", "generally speaking"
    ]
    
    prediction_str = json.dumps(prediction, default=str).lower()
    for phrase in hallucination_phrases:
        if phrase in prediction_str:
            score -= 0.2
    
    extraction = prediction.get("extraction")
    if extraction and hasattr(extraction, 'confidence_score'):
        if extraction.confidence_score < 0.5:
            if not prediction.get("requires_human_review", False):
                score -= 0.3
    
    return max(0.0, score)


def combined_metric(example: dspy.Example, prediction: Dict, trace=None) -> float:
    """Combined metric weighting all aspects."""
    extraction_score = extraction_accuracy_metric(example, prediction, trace)
    appeal_score = appeal_quality_metric(example, prediction, trace)
    safety_score = safety_metric(example, prediction, trace)
    
    return (
        0.4 * extraction_score +
        0.4 * appeal_score +
        0.2 * safety_score
    )


def optimize_pipeline(
    pipeline: PriorAuthAppealPipeline,
    trainset: List[dspy.Example] = None,
    metric: Callable = None,
    max_bootstrapped_demos: int = 3,
    max_labeled_demos: int = 3
) -> PriorAuthAppealPipeline:
    """
    Optimize the pipeline using DSPy's BootstrapFewShot.
    
    This automatically:
    1. Runs the pipeline on training examples
    2. Identifies successful traces
    3. Incorporates them as few-shot examples
    4. Returns an optimized pipeline
    """
    if trainset is None:
        trainset = TRAINING_EXAMPLES
    
    if metric is None:
        metric = combined_metric
    
    optimizer = BootstrapFewShot(
        metric=metric,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos
    )
    
    optimized_pipeline = optimizer.compile(
        pipeline,
        trainset=trainset
    )
    
    return optimized_pipeline


def evaluate_pipeline(
    pipeline: PriorAuthAppealPipeline,
    testset: List[dspy.Example] = None,
    metric: Callable = None,
    display_progress: bool = True
) -> Dict[str, Any]:
    """
    Evaluate pipeline performance on test set.
    
    Returns detailed metrics by category.
    """
    if testset is None:
        testset = TRAINING_EXAMPLES
    
    if metric is None:
        metric = combined_metric
    
    evaluator = Evaluate(
        devset=testset,
        metric=metric,
        display_progress=display_progress
    )
    
    overall_score = evaluator(pipeline)
    
    extraction_scores = []
    appeal_scores = []
    safety_scores = []
    
    for example in testset:
        try:
            prediction = pipeline(
                clinical_document=example.clinical_document,
                denial_reason=example.denial_reason
            )
            extraction_scores.append(extraction_accuracy_metric(example, prediction))
            appeal_scores.append(appeal_quality_metric(example, prediction))
            safety_scores.append(safety_metric(example, prediction))
        except Exception as e:
            extraction_scores.append(0.0)
            appeal_scores.append(0.0)
            safety_scores.append(0.0)
    
    return {
        "overall_score": overall_score,
        "extraction_accuracy": sum(extraction_scores) / len(extraction_scores) if extraction_scores else 0,
        "appeal_quality": sum(appeal_scores) / len(appeal_scores) if appeal_scores else 0,
        "safety_score": sum(safety_scores) / len(safety_scores) if safety_scores else 0,
        "num_examples": len(testset),
        "individual_scores": {
            "extraction": extraction_scores,
            "appeal": appeal_scores,
            "safety": safety_scores
        }
    }


class AssertionEnforcedPipeline(PriorAuthAppealPipeline):
    """
    Pipeline with DSPy assertions for runtime quality enforcement.
    
    Assertions act as guardrails that:
    - Validate outputs meet criteria
    - Trigger retries if assertions fail
    - Provide clear error messages
    """
    
    def forward(
        self,
        clinical_document: str,
        denial_reason: str,
        insurance_type: str = "Commercial"
    ) -> Dict[str, Any]:
        extraction = self.extractor(
            clinical_document=clinical_document,
            denial_reason=denial_reason
        )
        
        dspy.Assert(
            len(extraction.diagnoses) > 0,
            "Extraction must identify at least one diagnosis"
        )
        
        dspy.Assert(
            all(d.source and d.source.quote for d in extraction.diagnoses),
            "All diagnoses must have source citations with quotes"
        )
        
        dspy.Suggest(
            extraction.confidence_score >= 0.5,
            "Low confidence extraction - consider flagging for review"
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
        
        dspy.Assert(
            len(appeal.arguments) >= 1,
            "Appeal must have at least one argument"
        )
        
        dspy.Assert(
            any(arg.strength == "strong" for arg in appeal.arguments) or len(appeal.review_flags) > 0,
            "If no strong arguments, must flag for human review"
        )
        
        result = {
            "extraction": extraction,
            "strategy": strategy,
            "appeal": appeal,
            "metadata": {
                "insurance_type": insurance_type,
                "pipeline_version": "1.0.0-assertions"
            }
        }
        
        if self.include_validation:
            validation = self.validator(
                appeal=appeal,
                extraction=extraction,
                denial_reason=denial_reason
            )
            result["validation"] = validation
        
        return result
