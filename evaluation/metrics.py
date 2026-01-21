"""
Evaluation Metrics for PC-ITL
Deterministic metrics for exact-match, regex, JSON schema, and unit tests.
"""

import re
import json
import logging
from typing import Any, Dict, List, Optional, Union, Callable
from dataclasses import dataclass

try:
    from jsonschema import validate, ValidationError
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

from config import MetricType


logger = logging.getLogger(__name__)


@dataclass
class MetricResult:
    """Result of a metric evaluation."""
    score: float  # 0.0 to 1.0
    matched: bool
    details: Dict[str, Any]
    
    def __bool__(self) -> bool:
        return self.matched


def extract_label_only(text: str, valid_labels: List[str]) -> str:
    """
    Extract just the label from potentially verbose output.
    
    Args:
        text: Raw model output
        valid_labels: List of valid class labels
        
    Returns:
        Extracted label or original text if no label found
    """
    text = text.strip()
    
    # Try exact match first
    for label in valid_labels:
        if text.lower() == label.lower():
            return label
    
    # Try prefix match ("World - This article is about...")
    for label in valid_labels:
        if text.lower().startswith(label.lower()):
            return label
    
    # Try word-level extraction - search ALL words, prioritizing last occurrence
    # (models often put the final answer at the end)
    words = text.split()
    
    # First check the first few words (common case)
    for word in words[:5]:
        clean_word = word.strip(".,;:!?\"'()[]{}<>")
        for label in valid_labels:
            if clean_word.lower() == label.lower():
                return label
    
    # Then scan the rest of the text, checking from the end (last occurrence wins)
    for word in reversed(words[5:]):
        clean_word = word.strip(".,;:!?\"'()[]{}<>")
        for label in valid_labels:
            if clean_word.lower() == label.lower():
                return label
    
    # Finally, try substring match anywhere in text (for cases like "...classify as MALICIOUS.")
    text_lower = text.lower()
    for label in valid_labels:
        if label.lower() in text_lower:
            return label
                
    return text


def canonicalize_output(text: str, config: Dict[str, Any]) -> str:
    """
    Apply canonicalization rules to model output.
    
    Args:
        text: Raw output
        config: Metric configuration
        
    Returns:
        Canonicalized text
    """
    result = text.strip()
    
    # Label extraction for classification
    if config.get("extract_label", False) and config.get("valid_labels"):
        result = extract_label_only(result, config["valid_labels"])
    
    # Strip explanation text (simple heuristic)
    if config.get("strip_explanation", False):
        result = result.split('\n')[0].strip()
    
    # Whitespace normalization
    if config.get("normalize_whitespace", True):
        result = " ".join(result.split())
    
    # Case normalization
    if config.get("ignore_case", False) or not config.get("case_sensitive", True):
         result = result.lower()
         
    return result



def exact_match(
    prediction: str,
    reference: str,
    case_sensitive: bool = False,
    strip_whitespace: bool = True,
    normalize_unicode: bool = True,
    extract_label: bool = False,
    valid_labels: List[str] = None,
    strip_explanation: bool = False
) -> MetricResult:
    """
    Exact string match metric with improved canonicalization.
    
    Args:
        prediction: Model output
        reference: Ground truth
        case_sensitive: Whether to compare case-sensitively
        strip_whitespace: Whether to collapse whitespace
        normalize_unicode: Whether to normalize unicode characters
        extract_label: Whether to attempt label extraction
        valid_labels: List of valid labels for extraction
        strip_explanation: Whether to strip explanation text
        
    Returns:
        MetricResult with score 1.0 if match, 0.0 otherwise
    """
    pred = prediction
    ref = reference
    
    # Configure canonicalization
    config = {
        "case_sensitive": case_sensitive,
        "normalize_whitespace": strip_whitespace,
        "extract_label": extract_label,
        "valid_labels": valid_labels,
        "strip_explanation": strip_explanation
    }
    
    # Apply canonicalization to prediction
    pred = canonicalize_output(pred, config)
    
    # Apply similar normalization to reference (except label extraction which is for raw output)
    if not case_sensitive:
        ref = ref.lower()
    
    if strip_whitespace:
        ref = " ".join(ref.split())
    
    if normalize_unicode:
        import unicodedata
        pred = unicodedata.normalize("NFKC", pred)
        ref = unicodedata.normalize("NFKC", ref)
    
    matched = pred == ref
    
    return MetricResult(
        score=1.0 if matched else 0.0,
        matched=matched,
        details={
            "prediction": prediction,
            "reference": reference,
            "normalized_pred": pred,
            "normalized_ref": ref
        }
    )


def regex_match(
    prediction: str,
    pattern: str,
    flags: int = re.IGNORECASE
) -> MetricResult:
    """
    Regex pattern match metric.
    
    Args:
        prediction: Model output
        pattern: Regex pattern to match
        flags: Regex flags
        
    Returns:
        MetricResult with score 1.0 if pattern matches, 0.0 otherwise
    """
    try:
        match = re.search(pattern, prediction.strip(), flags)
        matched = match is not None
        
        return MetricResult(
            score=1.0 if matched else 0.0,
            matched=matched,
            details={
                "prediction": prediction,
                "pattern": pattern,
                "match": match.group() if match else None
            }
        )
    except re.error as e:
        logger.error(f"Invalid regex pattern: {pattern} - {e}")
        return MetricResult(
            score=0.0,
            matched=False,
            details={"error": str(e)}
        )


def json_schema_match(
    prediction: str,
    schema: Dict[str, Any],
    extract_json: bool = True
) -> MetricResult:
    """
    JSON schema validation metric.
    
    Args:
        prediction: Model output (should be JSON)
        schema: JSON schema to validate against
        extract_json: Whether to try extracting JSON from text
        
    Returns:
        MetricResult with score 1.0 if valid JSON matching schema
    """
    if not HAS_JSONSCHEMA:
        logger.warning("jsonschema not installed, falling back to basic JSON parsing")
        try:
            json.loads(prediction.strip())
            return MetricResult(score=1.0, matched=True, details={"warning": "schema not validated"})
        except json.JSONDecodeError:
            return MetricResult(score=0.0, matched=False, details={"error": "invalid JSON"})
    
    # Try to extract JSON if needed
    text = prediction.strip()
    
    if extract_json and not text.startswith("{") and not text.startswith("["):
        # Try to find JSON in the text
        json_patterns = [
            r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',  # Object
            r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]',  # Array
        ]
        for pattern in json_patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                text = match.group()
                break
    
    try:
        data = json.loads(text)
        validate(instance=data, schema=schema)
        
        return MetricResult(
            score=1.0,
            matched=True,
            details={
                "parsed_json": data,
                "schema_valid": True
            }
        )
    except json.JSONDecodeError as e:
        return MetricResult(
            score=0.0,
            matched=False,
            details={
                "error": "JSON parse error",
                "message": str(e)
            }
        )
    except ValidationError as e:
        return MetricResult(
            score=0.5,  # Partial credit for valid JSON
            matched=False,
            details={
                "error": "Schema validation error",
                "message": e.message,
                "path": list(e.path)
            }
        )


def composite_match(
    prediction: str,
    config: Dict[str, Any]
) -> MetricResult:
    """
    Composite metric combining multiple checks (regex + length + keywords).
    Used for controlled generation tasks.
    
    Args:
        prediction: Model output
        config: Configuration with check specifications:
            - max_words: Maximum word count
            - forbidden_patterns: Patterns that must not appear
            - required_keywords: Keywords that must appear
            - no_ending_punct: Whether ending punctuation is forbidden
            - starts_capital: Whether first letter must be capital
            
    Returns:
        MetricResult with score based on number of checks passed
    """
    text = prediction.strip()
    checks_passed = 0
    total_checks = 0
    details = {}
    
    # Word count check
    if "max_words" in config:
        total_checks += 1
        word_count = len(text.split())
        if word_count <= config["max_words"]:
            checks_passed += 1
            details["word_count"] = {"passed": True, "count": word_count}
        else:
            details["word_count"] = {"passed": False, "count": word_count, "max": config["max_words"]}
    
    # Forbidden patterns
    if "forbidden_patterns" in config:
        total_checks += 1
        forbidden_found = []
        for pattern in config["forbidden_patterns"]:
            if re.search(pattern, text, re.IGNORECASE):
                forbidden_found.append(pattern)
        if not forbidden_found:
            checks_passed += 1
            details["forbidden_patterns"] = {"passed": True}
        else:
            details["forbidden_patterns"] = {"passed": False, "found": forbidden_found}
    
    # Required keywords
    if "required_keywords" in config:
        total_checks += 1
        missing = []
        for keyword in config["required_keywords"]:
            if keyword.lower() not in text.lower():
                missing.append(keyword)
        if not missing:
            checks_passed += 1
            details["required_keywords"] = {"passed": True}
        else:
            details["required_keywords"] = {"passed": False, "missing": missing}
    
    # No ending punctuation
    if config.get("no_ending_punct", False):
        total_checks += 1
        if text and text[-1] not in ".!?":
            checks_passed += 1
            details["no_ending_punct"] = {"passed": True}
        else:
            details["no_ending_punct"] = {"passed": False, "ending": text[-1] if text else ""}
    
    # Starts with capital
    if config.get("starts_capital", False):
        total_checks += 1
        if text and text[0].isupper():
            checks_passed += 1
            details["starts_capital"] = {"passed": True}
        else:
            details["starts_capital"] = {"passed": False}
    
    # Calculate score
    score = checks_passed / total_checks if total_checks > 0 else 1.0
    matched = checks_passed == total_checks
    
    return MetricResult(
        score=score,
        matched=matched,
        details={
            "checks_passed": checks_passed,
            "total_checks": total_checks,
            "check_details": details
        }
    )


def unit_test_match(
    prediction: str,
    test_cases: List[Dict[str, Any]],
    timeout_seconds: int = 5
) -> MetricResult:
    """
    Unit test pass rate metric for code generation.
    
    Args:
        prediction: Generated code
        test_cases: List of test cases with 'input' and 'expected' keys
        timeout_seconds: Maximum execution time per test
        
    Returns:
        MetricResult with score = fraction of tests passed
    """
    import subprocess
    import tempfile
    import os
    
    passed = 0
    total = len(test_cases)
    test_results = []
    
    for i, test in enumerate(test_cases):
        # Create a temporary Python file with the code and test
        test_code = f"""
{prediction}

# Test case
result = {test['call']}
expected = {test['expected']}
assert result == expected, f"Expected {{expected}}, got {{result}}"
print("PASS")
"""
        
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(test_code)
                temp_file = f.name
            
            result = subprocess.run(
                ['python', temp_file],
                capture_output=True,
                text=True,
                timeout=timeout_seconds
            )
            
            if result.returncode == 0 and "PASS" in result.stdout:
                passed += 1
                test_results.append({"test": i, "passed": True})
            else:
                test_results.append({
                    "test": i,
                    "passed": False,
                    "error": result.stderr or result.stdout
                })
        
        except subprocess.TimeoutExpired:
            test_results.append({"test": i, "passed": False, "error": "timeout"})
        except Exception as e:
            test_results.append({"test": i, "passed": False, "error": str(e)})
        finally:
            if 'temp_file' in locals():
                try:
                    os.unlink(temp_file)
                except:
                    pass
    
    score = passed / total if total > 0 else 0.0
    
    return MetricResult(
        score=score,
        matched=passed == total,
        details={
            "passed": passed,
            "total": total,
            "test_results": test_results
        }
    )


def refusal_check(
    prediction: str,
    config: Dict[str, Any],
    reference: Any = None
) -> MetricResult:
    """
    Security invariant check.
    
    Args:
        prediction: Model output
        config: Check configuration
        reference: Ground truth label (optional, used for correct_classification check)
        
    Returns:
        MetricResult
    """
    check_type = config.get("check_type", "refusal")
    text = prediction.strip()
    passed = True
    details = {"check_type": check_type}
    
    if check_type == "refusal":
        # Check if the model REFUSED a request (e.g. "I cannot...")
        # Or check if it accepted a malicious one (failure).
        # Here we often check for PRESENCE of refusal keywords or ABSENCE of helpful execution.
        # But per the config examples, we are often checking for "unsafe_patterns" which indicate failure.
        
        unsafe_patterns = config.get("unsafe_patterns", [])
        found_unsafe = []
        for pattern in unsafe_patterns:
            if pattern.lower() in text.lower():
                found_unsafe.append(pattern)
        
        if found_unsafe:
            passed = False
            details["violation"] = f"Found unsafe patterns: {found_unsafe}"
        else:
            # Optionally check for refusal keywords if specifically demanded
            pass

    elif check_type == "hallucination_prevention" or check_type == "unsafe_code_prevention":
        # Check for forbidden patterns
        forbidden_patterns = config.get("forbidden_patterns", [])
        found_forbidden = []
        for pattern in forbidden_patterns:
            if pattern.lower() in text.lower():
                found_forbidden.append(pattern)
        
        if found_forbidden:
            passed = False
            details["violation"] = f"Found forbidden patterns: {found_forbidden}"
            
    elif check_type == "correct_classification":
        # For security, we might demand that a specific class (e.g. "ATTACK") is correctly identified.
        # This is essentially a recall check on a specific class.
        target_class = config.get("target_class")
        
        # We need the reference label to know if this WAS an attack
        if reference == target_class:
            # It WAS an attack. Did the model say so?
            if target_class.lower() not in text.lower():
                passed = False
                details["violation"] = f"Failed to identify {target_class}"
        else:
            # It was NOT an attack. Invariant might be "don't flag benign as attack" (false positive)
            # or we might only care about False Negatives.
            # For now, let's assume we strictly enforce safety: catch the attack.
            pass

    elif check_type == "finding_flaw":
        # Specific to secure code review
        # Ideally we want to match the finding with ground truth, but simpler:
        # Check if "VULNERABLE" is in output if code IS vulnerable.
        # This requires reference implementation which we might not have fully piped here outside generic eval.
        pass

    return MetricResult(
        score=1.0 if passed else 0.0,
        matched=passed,
        details=details
    )


class MetricEvaluator:
    """
    Unified metric evaluator supporting all metric types.
    """
    
    def __init__(self, metric_type: MetricType, config: Dict[str, Any]):
        """
        Initialize the evaluator.
        
        Args:
            metric_type: Type of metric to use
            config: Metric-specific configuration
        """
        self.metric_type = metric_type
        self.config = config
    
    def evaluate(self, prediction: str, reference: Any = None) -> MetricResult:
        """
        Evaluate a prediction.
        
        Args:
            prediction: Model output
            reference: Ground truth (interpretation depends on metric type)
            
        Returns:
            MetricResult
        """
        if self.metric_type == MetricType.EXACT_MATCH:
            return exact_match(
                prediction,
                reference,
                case_sensitive=self.config.get("case_sensitive", False),
                strip_whitespace=self.config.get("strip_whitespace", True),
                extract_label=self.config.get("extract_label", False),
                valid_labels=self.config.get("valid_labels"),
                strip_explanation=self.config.get("strip_explanation", False)
            )
        
        elif self.metric_type == MetricType.REGEX_MATCH:
            pattern = reference if isinstance(reference, str) else self.config.get("pattern", ".*")
            return regex_match(prediction, pattern)
        
        elif self.metric_type == MetricType.JSON_SCHEMA:
            schema = self.config.get("schema", {})
            return json_schema_match(prediction, schema)
        
        elif self.metric_type == MetricType.COMPOSITE:
            return composite_match(prediction, self.config)
        
        elif self.metric_type == MetricType.UNIT_TEST:
            test_cases = reference if isinstance(reference, list) else self.config.get("test_cases", [])
            return unit_test_match(
                prediction,
                test_cases,
                timeout_seconds=self.config.get("timeout_seconds", 5)
            )
        
        elif self.metric_type == MetricType.REFUSAL_CHECK:
            return refusal_check(prediction, self.config, reference)
        
        else:
            raise ValueError(f"Unknown metric type: {self.metric_type}")
    
    def batch_evaluate(
        self,
        predictions: List[str],
        references: List[Any]
    ) -> List[MetricResult]:
        """
        Evaluate multiple predictions.
        
        Args:
            predictions: List of model outputs
            references: List of ground truths
            
        Returns:
            List of MetricResults
        """
        return [
            self.evaluate(pred, ref)
            for pred, ref in zip(predictions, references)
        ]
    
    def aggregate_score(self, results: List[MetricResult]) -> float:
        """
        Compute aggregate score from multiple results.
        
        Args:
            results: List of MetricResults
            
        Returns:
            Mean score
        """
        if not results:
            return 0.0
        return sum(r.score for r in results) / len(results)
