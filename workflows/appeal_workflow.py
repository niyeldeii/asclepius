"""
Multi-Step Appeal Generation Workflow
Demonstrates modular, production-ready LLM orchestration

Workflow Stages:
1. Document Preprocessing - Chunk and prepare clinical notes
2. Structured Extraction - Extract medical facts with citations
3. Evidence Analysis - Identify strongest appeal arguments
4. Appeal Generation - Generate formal appeal document
5. Quality Validation - Final guardrails and human review flags
"""

import json
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime


class WorkflowStage(Enum):
    PREPROCESSING = "preprocessing"
    EXTRACTION = "extraction"
    ANALYSIS = "analysis"
    GENERATION = "generation"
    VALIDATION = "validation"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class WorkflowState:
    """Immutable state object passed between workflow stages."""
    stage: WorkflowStage
    document_text: str
    denial_reason: str
    insurance_type: str = "Commercial"
    appeal_level: str = "first_level"
    
    preprocessed_chunks: List[str] = field(default_factory=list)
    extraction_result: Optional[Dict] = None
    analysis_result: Optional[Dict] = None
    appeal_result: Optional[Dict] = None
    
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def advance_to(self, next_stage: WorkflowStage) -> 'WorkflowState':
        """Create new state with advanced stage."""
        return WorkflowState(
            stage=next_stage,
            document_text=self.document_text,
            denial_reason=self.denial_reason,
            insurance_type=self.insurance_type,
            appeal_level=self.appeal_level,
            preprocessed_chunks=self.preprocessed_chunks,
            extraction_result=self.extraction_result,
            analysis_result=self.analysis_result,
            appeal_result=self.appeal_result,
            errors=self.errors,
            warnings=self.warnings,
            metadata=self.metadata,
            created_at=self.created_at,
            updated_at=datetime.now().isoformat()
        )


class AppealWorkflow:
    """
    Orchestrates the multi-step appeal generation process.
    
    Design Principles:
    1. Each stage is independent and testable
    2. State is immutable - new state created at each transition
    3. Failures are graceful with detailed error tracking
    4. Human review points are explicit
    """
    
    def __init__(
        self,
        llm_client,
        extraction_schema: dict,
        appeal_schema: dict,
        max_chunk_tokens: int = 4000
    ):
        self.llm_client = llm_client
        self.extraction_schema = extraction_schema
        self.appeal_schema = appeal_schema
        self.max_chunk_tokens = max_chunk_tokens
        
        from prompts import get_extraction_prompt, get_appeal_prompt
        self.get_extraction_prompt = get_extraction_prompt
        self.get_appeal_prompt = get_appeal_prompt
        
    def run(self, document_text: str, denial_reason: str, **kwargs) -> WorkflowState:
        """
        Execute the complete appeal workflow.
        
        Args:
            document_text: Raw clinical document text
            denial_reason: Insurance denial reason
            **kwargs: Additional options (insurance_type, appeal_level)
            
        Returns:
            Final WorkflowState with results or errors
        """
        state = WorkflowState(
            stage=WorkflowStage.PREPROCESSING,
            document_text=document_text,
            denial_reason=denial_reason,
            insurance_type=kwargs.get('insurance_type', 'Commercial'),
            appeal_level=kwargs.get('appeal_level', 'first_level')
        )
        
        try:
            state = self._preprocess(state)
            if state.stage == WorkflowStage.FAILED:
                return state
                
            state = self._extract(state)
            if state.stage == WorkflowStage.FAILED:
                return state
                
            state = self._analyze(state)
            if state.stage == WorkflowStage.FAILED:
                return state
                
            state = self._generate(state)
            if state.stage == WorkflowStage.FAILED:
                return state
                
            state = self._validate(state)
            
        except Exception as e:
            state.errors.append(f"Workflow exception: {str(e)}")
            state = state.advance_to(WorkflowStage.FAILED)
            
        return state
    
    def _preprocess(self, state: WorkflowState) -> WorkflowState:
        """Stage 1: Document preprocessing and chunking."""
        chunks = self._chunk_document(state.document_text)
        
        if not chunks:
            state.errors.append("Document preprocessing failed - no valid content")
            return state.advance_to(WorkflowStage.FAILED)
        
        state.preprocessed_chunks = chunks
        state.metadata['chunk_count'] = len(chunks)
        state.metadata['preprocessing_complete'] = datetime.now().isoformat()
        
        return state.advance_to(WorkflowStage.EXTRACTION)
    
    def _extract(self, state: WorkflowState) -> WorkflowState:
        """Stage 2: Structured extraction from clinical notes."""
        combined_text = "\n\n---\n\n".join(state.preprocessed_chunks)
        
        prompt = self.get_extraction_prompt(
            document_text=combined_text,
            denial_reason=state.denial_reason,
            schema=self.extraction_schema,
            include_few_shot=True
        )
        
        try:
            response = self._call_llm(prompt)
            extraction = self._parse_json_response(response)
            
            if not extraction:
                state.errors.append("Extraction failed - could not parse response")
                return state.advance_to(WorkflowStage.FAILED)
            
            validation_errors = self._validate_extraction(extraction)
            if validation_errors:
                state.warnings.extend(validation_errors)
            
            state.extraction_result = extraction
            state.metadata['extraction_complete'] = datetime.now().isoformat()
            state.metadata['extraction_prompt_version'] = prompt['metadata']['prompt_version']
            
            return state.advance_to(WorkflowStage.ANALYSIS)
            
        except Exception as e:
            state.errors.append(f"Extraction error: {str(e)}")
            return state.advance_to(WorkflowStage.FAILED)
    
    def _analyze(self, state: WorkflowState) -> WorkflowState:
        """Stage 3: Analyze extraction to identify strongest arguments."""
        extraction = state.extraction_result
        
        analysis = {
            'denial_category': self._categorize_denial(state.denial_reason),
            'available_evidence': [],
            'evidence_gaps': [],
            'recommended_argument_types': [],
            'strength_assessment': {}
        }
        
        if extraction.get('prior_treatments_tried'):
            analysis['available_evidence'].append('failed_conservative_treatment')
            analysis['strength_assessment']['failed_alternatives'] = 'strong'
        else:
            analysis['evidence_gaps'].append('No documented failed treatments')
        
        medical_evidence = extraction.get('medical_necessity_evidence', [])
        evidence_types = [e.get('criterion_type') for e in medical_evidence]
        analysis['available_evidence'].extend(evidence_types)
        
        if 'clinical_guidelines_met' in evidence_types:
            analysis['strength_assessment']['clinical_guidelines'] = 'strong'
        if 'specialist_recommendation' in evidence_types:
            analysis['strength_assessment']['specialist_opinion'] = 'moderate'
        if 'diagnostic_results' in evidence_types:
            analysis['strength_assessment']['objective_findings'] = 'strong'
        
        diagnoses = extraction.get('diagnoses', [])
        severe_diagnoses = [d for d in diagnoses if d.get('severity') in ['severe', 'critical']]
        if severe_diagnoses:
            analysis['available_evidence'].append('severity_documentation')
            analysis['strength_assessment']['medical_necessity'] = 'strong'
        
        analysis['recommended_argument_types'] = self._prioritize_arguments(
            analysis['denial_category'],
            analysis['available_evidence']
        )
        
        state.analysis_result = analysis
        state.metadata['analysis_complete'] = datetime.now().isoformat()
        
        return state.advance_to(WorkflowStage.GENERATION)
    
    def _generate(self, state: WorkflowState) -> WorkflowState:
        """Stage 4: Generate appeal arguments."""
        prompt = self.get_appeal_prompt(
            extracted_data=state.extraction_result,
            denial_reason=state.denial_reason,
            insurance_type=state.insurance_type,
            appeal_level=state.appeal_level,
            schema=self.appeal_schema
        )
        
        try:
            response = self._call_llm(prompt)
            appeal = self._parse_json_response(response)
            
            if not appeal:
                state.errors.append("Appeal generation failed - could not parse response")
                return state.advance_to(WorkflowStage.FAILED)
            
            appeal['generation_metadata'] = {
                'model_used': self.llm_client.get('model', 'unknown'),
                'prompt_version': prompt['metadata']['prompt_version'],
                'analysis_used': state.analysis_result
            }
            
            state.appeal_result = appeal
            state.metadata['generation_complete'] = datetime.now().isoformat()
            
            return state.advance_to(WorkflowStage.VALIDATION)
            
        except Exception as e:
            state.errors.append(f"Generation error: {str(e)}")
            return state.advance_to(WorkflowStage.FAILED)
    
    def _validate(self, state: WorkflowState) -> WorkflowState:
        """Stage 5: Final validation and human review flagging."""
        appeal = state.appeal_result
        
        review_flags = []
        
        if state.warnings:
            review_flags.append("WARNINGS_PRESENT")
        
        arguments = appeal.get('primary_arguments', [])
        if not any(arg.get('strength') == 'strong' for arg in arguments):
            review_flags.append("NO_STRONG_ARGUMENTS")
            state.warnings.append("No strong arguments identified - may need additional evidence")
        
        for arg in arguments:
            if not arg.get('supporting_evidence'):
                review_flags.append("UNSUPPORTED_ARGUMENT")
                state.warnings.append(f"Argument lacks supporting evidence: {arg.get('argument_type')}")
        
        extraction = state.extraction_result
        treatment = extraction.get('proposed_treatment', {})
        if treatment.get('urgency') == 'emergent':
            review_flags.append("EMERGENT_CASE")
        
        appeal['generation_metadata']['human_review_flags'] = list(set(review_flags))
        appeal['generation_metadata']['requires_human_review'] = len(review_flags) > 0
        
        state.appeal_result = appeal
        state.metadata['validation_complete'] = datetime.now().isoformat()
        state.metadata['review_flags'] = review_flags
        
        return state.advance_to(WorkflowStage.COMPLETE)
    
    def _chunk_document(self, text: str) -> List[str]:
        """Split document into processable chunks."""
        section_markers = [
            "HISTORY OF PRESENT ILLNESS",
            "PAST MEDICAL HISTORY",
            "MEDICATIONS",
            "ALLERGIES",
            "PHYSICAL EXAMINATION",
            "ASSESSMENT",
            "PLAN",
            "IMPRESSION",
            "RECOMMENDATIONS"
        ]
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        lines = text.split('\n')
        for line in lines:
            is_section_header = any(marker in line.upper() for marker in section_markers)
            
            if is_section_header and current_chunk:
                chunks.append('\n'.join(current_chunk))
                current_chunk = []
                current_length = 0
            
            current_chunk.append(line)
            current_length += len(line.split())
            
            if current_length > self.max_chunk_tokens:
                chunks.append('\n'.join(current_chunk))
                current_chunk = []
                current_length = 0
        
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        return [c for c in chunks if c.strip()]
    
    def _call_llm(self, prompt: dict) -> str:
        """Make LLM API call. Override for actual implementation."""
        if callable(self.llm_client):
            return self.llm_client(prompt)
        raise NotImplementedError("LLM client not properly configured")
    
    def _parse_json_response(self, response: str) -> Optional[dict]:
        """Extract and parse JSON from LLM response."""
        import re
        
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        try:
            start = response.index('{')
            depth = 0
            for i, char in enumerate(response[start:], start):
                if char == '{':
                    depth += 1
                elif char == '}':
                    depth -= 1
                    if depth == 0:
                        return json.loads(response[start:i+1])
        except (ValueError, json.JSONDecodeError):
            pass
        
        return None
    
    def _validate_extraction(self, extraction: dict) -> List[str]:
        """Validate extraction quality."""
        warnings = []
        
        if not extraction.get('diagnoses'):
            warnings.append("No diagnoses extracted")
        if not extraction.get('medical_necessity_evidence'):
            warnings.append("No medical necessity evidence extracted")
        
        confidence = extraction.get('extraction_metadata', {}).get('confidence_score', 1.0)
        if confidence < 0.7:
            warnings.append(f"Low extraction confidence: {confidence:.2f}")
        
        return warnings
    
    def _categorize_denial(self, denial_reason: str) -> str:
        """Categorize denial for argument strategy."""
        denial_lower = denial_reason.lower()
        
        if "not medically necessary" in denial_lower:
            return "medical_necessity"
        elif "experimental" in denial_lower or "investigational" in denial_lower:
            return "experimental"
        elif "conservative" in denial_lower or "step therapy" in denial_lower:
            return "step_therapy"
        elif "out of network" in denial_lower:
            return "network"
        else:
            return "general"
    
    def _prioritize_arguments(self, denial_category: str, available_evidence: List[str]) -> List[str]:
        """Determine best argument types based on denial and evidence."""
        priority_map = {
            "medical_necessity": [
                "medical_necessity",
                "clinical_guidelines",
                "specialist_opinion",
                "failed_alternatives"
            ],
            "experimental": [
                "peer_reviewed_evidence",
                "clinical_guidelines",
                "standard_of_care"
            ],
            "step_therapy": [
                "failed_alternatives",
                "contraindications",
                "medical_necessity"
            ],
            "network": [
                "plan_coverage_interpretation",
                "specialized_care",
                "continuity_of_care"
            ],
            "general": [
                "medical_necessity",
                "clinical_guidelines",
                "failed_alternatives"
            ]
        }
        
        return priority_map.get(denial_category, priority_map["general"])
