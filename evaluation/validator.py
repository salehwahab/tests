"""
Validator for PC-ITL
Runs student model on held-out validation data and computes aggregate scores.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm

from config import TaskConfig, MetricType
from evaluation.metrics import MetricEvaluator, MetricResult


logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of validating a prompt on the validation set."""
    prompt: str
    score: float
    num_samples: int
    individual_results: List[MetricResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def accuracy(self) -> float:
        """Fraction of samples that matched exactly."""
        if not self.individual_results:
            return 0.0
        return sum(1 for r in self.individual_results if r.matched) / len(self.individual_results)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "score": self.score,
            "accuracy": self.accuracy,
            "num_samples": self.num_samples,
            "metadata": self.metadata
        }


class Validator:
    """
    Validates prompts by running the student model on held-out data.
    This is the core component that determines acceptance decisions.
    """
    
    def __init__(
        self,
        student_model,  # StudentModel instance
        task_config: TaskConfig,
        validation_data: List[Dict[str, Any]],
        metric_evaluator: Optional[MetricEvaluator] = None
    ):
        """
        Initialize the validator.
        
        Args:
            student_model: The student model to evaluate
            task_config: Task configuration
            validation_data: List of validation examples
            metric_evaluator: Optional custom metric evaluator
        """
        self.student_model = student_model
        self.task_config = task_config
        self.validation_data = validation_data
        
        # Create metric evaluator if not provided
        if metric_evaluator is None:
            self.metric_evaluator = MetricEvaluator(
                metric_type=task_config.metric_type,
                config=task_config.eval_config
            )
        else:
            self.metric_evaluator = metric_evaluator
        
        # Cache for responses
        self._response_cache: Dict[str, str] = {}
    
    def validate(
        self,
        prompt: str,
        max_samples: Optional[int] = None,
        use_cache: bool = True,
        show_progress: bool = True
    ) -> ValidationResult:
        """
        Validate a prompt on the validation set.
        
        Args:
            prompt: The prompt to validate
            max_samples: Maximum samples to evaluate (None = all)
            use_cache: Whether to use cached responses
            show_progress: Whether to show progress bar
            
        Returns:
            ValidationResult with aggregate score
        """
        samples = self.validation_data
        if max_samples:
            samples = samples[:max_samples]
        
        results = []
        responses = []
        
        iterator = tqdm(samples, desc="Validating", disable=not show_progress)
        
        for sample in iterator:
            # Format the prompt with the sample input
            input_text = sample.get("input", sample.get("text", ""))
            schema = sample.get("schema", "")
            
            formatted_prompt = prompt.replace("{input}", input_text)
            if "{schema}" in prompt and schema:
                formatted_prompt = formatted_prompt.replace("{schema}", schema)
            
            # Determine what to send to the model
            # Text-classification models should receive raw input, not prompt-formatted text
            from models.model_manager import HFTextClassificationModel
            is_text_classification = isinstance(self.student_model, HFTextClassificationModel)
            
            model_input = input_text if is_text_classification else formatted_prompt
            
            # Check cache
            cache_key = hash(model_input)
            if use_cache and cache_key in self._response_cache:
                response = self._response_cache[cache_key]
            else:
                # Generate response from student model
                response = self.student_model.generate(
                    model_input,
                    max_new_tokens=self.task_config.eval_config.get("max_tokens", 256),
                    temperature=0.0  # Deterministic for evaluation
                )
                
                if use_cache:
                    self._response_cache[cache_key] = response
            
            responses.append(response)
            
            # Evaluate response
            reference = sample.get("label", sample.get("target", sample.get("output", "")))
            result = self.metric_evaluator.evaluate(response, reference)
            results.append(result)
            
            # Update progress bar with running score
            if results:
                running_score = sum(r.score for r in results) / len(results)
                iterator.set_postfix({"score": f"{running_score:.3f}"})
        
        # Compute aggregate score
        aggregate_score = self.metric_evaluator.aggregate_score(results)
        
        return ValidationResult(
            prompt=prompt,
            score=aggregate_score,
            num_samples=len(results),
            individual_results=results,
            metadata={
                "task": self.task_config.name,
                "metric_type": self.task_config.metric_type.value
            }
        )
    
    def check_acceptance(
        self,
        candidate_result: ValidationResult,
        baseline_score: float,
        tolerance: float = 0.05
    ) -> Tuple[bool, str]:
        """
        Check if a candidate prompt should be accepted.
        
        Args:
            candidate_result: Validation result for the candidate
            baseline_score: Baseline score to compare against
            tolerance: Acceptable score degradation
            
        Returns:
            Tuple of (accepted, reason)
        """
        threshold = baseline_score - tolerance
        
        if candidate_result.score >= threshold:
            improvement = candidate_result.score - baseline_score
            if improvement > 0:
                return True, f"Accepted: score improved by {improvement:.3f}"
            else:
                return True, f"Accepted: score within tolerance ({candidate_result.score:.3f} >= {threshold:.3f})"
        else:
            gap = threshold - candidate_result.score
            return False, f"Rejected: score {candidate_result.score:.3f} below threshold {threshold:.3f} (gap: {gap:.3f})"
    
    def clear_cache(self):
        """Clear the response cache."""
        self._response_cache.clear()
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            "cache_size": len(self._response_cache)
        }


class BatchValidator:
    """
    Validates multiple prompts efficiently using batched inference.
    """
    
    def __init__(
        self,
        student_model,
        task_config: TaskConfig,
        validation_data: List[Dict[str, Any]],
        batch_size: int = 8
    ):
        """
        Initialize the batch validator.
        
        Args:
            student_model: The student model to evaluate
            task_config: Task configuration
            validation_data: List of validation examples
            batch_size: Batch size for inference
        """
        self.validator = Validator(student_model, task_config, validation_data)
        self.batch_size = batch_size
    
    def validate_batch(
        self,
        prompts: List[str],
        max_samples: Optional[int] = None
    ) -> List[ValidationResult]:
        """
        Validate multiple prompts.
        
        Args:
            prompts: List of prompts to validate
            max_samples: Maximum samples per prompt
            
        Returns:
            List of ValidationResults
        """
        results = []
        for prompt in tqdm(prompts, desc="Validating prompts"):
            result = self.validator.validate(
                prompt,
                max_samples=max_samples,
                show_progress=False
            )
            results.append(result)
        return results
    
    def rank_prompts(
        self,
        prompts: List[str],
        max_samples: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        """
        Rank prompts by their validation score.
        
        Args:
            prompts: List of prompts to rank
            max_samples: Maximum samples per prompt
            
        Returns:
            List of (prompt, score) tuples sorted by score descending
        """
        results = self.validate_batch(prompts, max_samples)
        ranked = [(r.prompt, r.score) for r in results]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
