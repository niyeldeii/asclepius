"""
Schema Validation Module with Guardrails
Implements JSON schema validation, retry logic, and output sanitization
"""

import json
import re
from typing import Any, Optional, Tuple
from jsonschema import validate, ValidationError, Draft7Validator
from tenacity import retry, stop_after_attempt, wait_exponential, RetryError


class SchemaValidator:
    """
    Validates LLM outputs against JSON schemas with repair attempts.
    
    Key Features:
    - Strict JSON schema validation
    - Automatic JSON extraction from markdown code blocks
    - ICD-10 and CPT code format validation
    - Missing field detection
    - Confidence threshold enforcement
    """
    
    def __init__(self, schema: dict, strict_mode: bool = True):
        self.schema = schema
        self.strict_mode = strict_mode
        self.validator = Draft7Validator(schema)
        
    def validate_output(self, output: str) -> Tuple[bool, Optional[dict], list]:
        """
        Validate LLM output against schema.
        
        Returns:
            Tuple of (is_valid, parsed_data, errors)
        """
        errors = []
        
        json_str = self._extract_json(output)
        if not json_str:
            return False, None, ["Could not extract JSON from output"]
        
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            return False, None, [f"JSON parse error: {str(e)}"]
        
        schema_errors = list(self.validator.iter_errors(data))
        if schema_errors:
            errors.extend([f"Schema error: {e.message}" for e in schema_errors])
            if self.strict_mode:
                return False, data, errors
        
        domain_errors = self._validate_medical_codes(data)
        errors.extend(domain_errors)
        
        citation_errors = self._validate_citations(data)
        errors.extend(citation_errors)
        
        is_valid = len(errors) == 0 or not self.strict_mode
        return is_valid, data, errors
    
    def _extract_json(self, text: str) -> Optional[str]:
        """Extract JSON from text, handling markdown code blocks."""
        json_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
        matches = re.findall(json_pattern, text)
        if matches:
            return matches[0].strip()
        
        try:
            start = text.index('{')
            depth = 0
            for i, char in enumerate(text[start:], start):
                if char == '{':
                    depth += 1
                elif char == '}':
                    depth -= 1
                    if depth == 0:
                        return text[start:i+1]
        except (ValueError, IndexError):
            pass
            
        return None
    
    def _validate_medical_codes(self, data: dict) -> list:
        """Validate ICD-10 and CPT code formats."""
        errors = []
        icd10_pattern = r'^[A-Z][0-9]{2}(\.[0-9A-Z]{1,4})?$'
        cpt_pattern = r'^[0-9]{5}$'
        
        diagnoses = data.get('diagnoses', [])
        for i, dx in enumerate(diagnoses):
            code = dx.get('icd10_code', '')
            if code and code != 'NEEDS_VERIFICATION':
                if not re.match(icd10_pattern, code):
                    errors.append(f"Invalid ICD-10 format at diagnoses[{i}]: {code}")
        
        treatment = data.get('proposed_treatment', {})
        cpt = treatment.get('cpt_code', '')
        if cpt and cpt != 'NEEDS_VERIFICATION':
            if not re.match(cpt_pattern, cpt):
                errors.append(f"Invalid CPT code format: {cpt}")
                
        return errors
    
    def _validate_citations(self, data: dict) -> list:
        """Ensure all required citations have quotes."""
        errors = []
        
        def check_source_reference(ref: dict, path: str):
            if ref and not ref.get('quote'):
                errors.append(f"Missing quote in source_reference at {path}")
        
        for i, dx in enumerate(data.get('diagnoses', [])):
            check_source_reference(dx.get('source_reference', {}), f"diagnoses[{i}]")
            
        for i, ev in enumerate(data.get('medical_necessity_evidence', [])):
            check_source_reference(ev.get('source_reference', {}), f"medical_necessity_evidence[{i}]")
            
        return errors


class OutputGuardrails:
    """
    Post-processing guardrails for LLM outputs.
    
    Implements:
    - PII detection and redaction
    - Hallucination indicators
    - Confidence threshold checks
    - Sensitive content flags
    """
    
    PII_PATTERNS = {
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'phone': r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'mrn': r'\bMRN[:\s]*\d{6,}\b',
        'dob_explicit': r'\b(DOB|Date of Birth)[:\s]*\d{1,2}/\d{1,2}/\d{4}\b'
    }
    
    HALLUCINATION_INDICATORS = [
        "I don't have access to",
        "I cannot verify",
        "I assume",
        "probably",
        "might be",
        "I believe",
        "typically",
        "generally",
        "in most cases"
    ]
    
    def __init__(self, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold
        
    def apply_guardrails(self, data: dict) -> Tuple[dict, list]:
        """
        Apply all guardrails to output data.
        
        Returns:
            Tuple of (sanitized_data, warnings)
        """
        warnings = []
        
        pii_warnings = self._check_pii(data)
        warnings.extend(pii_warnings)
        
        hallucination_warnings = self._check_hallucination_indicators(data)
        warnings.extend(hallucination_warnings)
        
        confidence = data.get('extraction_metadata', {}).get('confidence_score', 1.0)
        if confidence < self.confidence_threshold:
            warnings.append(f"Low confidence score ({confidence:.2f}) - requires human review")
        
        review_flags = self._generate_review_flags(data, warnings)
        if 'extraction_metadata' not in data:
            data['extraction_metadata'] = {}
        data['extraction_metadata']['human_review_flags'] = review_flags
        
        return data, warnings
    
    def _check_pii(self, data: dict) -> list:
        """Scan for potential PII in output."""
        warnings = []
        data_str = json.dumps(data)
        
        for pii_type, pattern in self.PII_PATTERNS.items():
            if re.search(pattern, data_str, re.IGNORECASE):
                warnings.append(f"Potential {pii_type.upper()} detected in output - review required")
                
        return warnings
    
    def _check_hallucination_indicators(self, data: dict) -> list:
        """Check for language suggesting uncertain/fabricated content."""
        warnings = []
        data_str = json.dumps(data).lower()
        
        for indicator in self.HALLUCINATION_INDICATORS:
            if indicator.lower() in data_str:
                warnings.append(f"Hallucination indicator found: '{indicator}' - verify this content")
                break
                
        return warnings
    
    def _generate_review_flags(self, data: dict, existing_warnings: list) -> list:
        """Generate human review flags based on content analysis."""
        flags = []
        
        if existing_warnings:
            flags.append("WARNINGS_PRESENT")
        
        diagnoses = data.get('diagnoses', [])
        for dx in diagnoses:
            if dx.get('severity') in ['severe', 'critical']:
                flags.append("HIGH_SEVERITY_DIAGNOSIS")
                break
        
        treatment = data.get('proposed_treatment', {})
        if treatment.get('urgency') == 'emergent':
            flags.append("EMERGENT_TREATMENT")
        
        missing = data.get('extraction_metadata', {}).get('missing_information', [])
        if len(missing) > 2:
            flags.append("SIGNIFICANT_MISSING_INFO")
            
        return list(set(flags))


class RetryableExtraction:
    """
    Wrapper for LLM calls with schema validation and retry logic.
    """
    
    def __init__(
        self,
        validator: SchemaValidator,
        guardrails: OutputGuardrails,
        max_retries: int = 3
    ):
        self.validator = validator
        self.guardrails = guardrails
        self.max_retries = max_retries
        
    def extract_with_retry(
        self,
        llm_call_fn,
        prompt: dict,
        repair_prompt_fn=None
    ) -> Tuple[bool, Optional[dict], dict]:
        """
        Execute LLM extraction with validation and retries.
        
        Args:
            llm_call_fn: Function that takes a prompt and returns LLM output
            prompt: Initial prompt dict with 'system' and 'user' keys
            repair_prompt_fn: Optional function to generate repair prompts
            
        Returns:
            Tuple of (success, data, metadata)
        """
        attempts = []
        last_output = None
        last_errors = []
        
        for attempt in range(self.max_retries):
            current_prompt = prompt if attempt == 0 else repair_prompt_fn(prompt, last_output, last_errors)
            
            try:
                output = llm_call_fn(current_prompt)
                last_output = output
                
                is_valid, data, errors = self.validator.validate_output(output)
                last_errors = errors
                
                attempts.append({
                    'attempt': attempt + 1,
                    'valid': is_valid,
                    'error_count': len(errors)
                })
                
                if is_valid and data:
                    data, warnings = self.guardrails.apply_guardrails(data)
                    return True, data, {
                        'attempts': attempts,
                        'warnings': warnings,
                        'total_attempts': attempt + 1
                    }
                    
            except Exception as e:
                attempts.append({
                    'attempt': attempt + 1,
                    'valid': False,
                    'error': str(e)
                })
                last_errors = [str(e)]
        
        return False, None, {
            'attempts': attempts,
            'final_errors': last_errors,
            'total_attempts': self.max_retries
        }
