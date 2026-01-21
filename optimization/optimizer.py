"""
Prompt Optimizer for PC-ITL
Core iterative optimization loop for performance-constrained prompt compression.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from config import TaskConfig, OptimizationConfig, MODEL_SPECS
from models.model_manager import StudentModel, TeacherModel
from models.student_info import StudentModelInfo
from models.student_info import StudentModelInfo
from prompts.guardrails import GuardrailChecker, create_guardrails_from_config
from evaluation.metrics import MetricEvaluator  # Added for invariant evaluation

from evaluation.validator import Validator, ValidationResult


logger = logging.getLogger(__name__)


@dataclass
class PromptCandidate:
    """A candidate prompt in the optimization process."""
    text: str
    token_count: int
    source: str  # "baseline", "teacher", "accepted"
    iteration: int
    score: Optional[float] = None
    accepted: bool = False
    rejection_reason: Optional[str] = None
    invariant_score: Optional[float] = None  # Score on security invariants


@dataclass
class OptimizationState:
    """Current state of the optimization process."""
    iteration: int = 0
    baseline_prompt: str = ""
    baseline_score: float = 0.0
    baseline_tokens: int = 0
    current_best_prompt: str = ""
    current_best_score: float = 0.0
    current_best_tokens: int = 0
    
    # History
    candidates: List[PromptCandidate] = field(default_factory=list)
    accepted_prompts: List[PromptCandidate] = field(default_factory=list)
    
    # Metrics
    iterations_without_improvement: int = 0
    total_proposals: int = 0
    total_accepted: int = 0
    
    @property
    def compression_ratio(self) -> float:
        """Current compression ratio (1 - current/baseline)."""
        if self.baseline_tokens == 0:
            return 0.0
        return 1 - (self.current_best_tokens / self.baseline_tokens)
    
    @property
    def acceptance_rate(self) -> float:
        """Rate of accepted proposals."""
        if self.total_proposals == 0:
            return 0.0
        return self.total_accepted / self.total_proposals


@dataclass
class OptimizationResult:
    """Final result of the optimization process."""
    original_prompt: str
    optimized_prompt: str
    original_score: float
    final_score: float
    original_tokens: int
    final_tokens: int
    compression_ratio: float
    iterations: int
    total_proposals: int
    total_accepted: int
    pareto_frontier: List[Tuple[int, float]]  # (tokens, score) pairs
    state: OptimizationState
    duration_seconds: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "original_tokens": self.original_tokens,
            "final_tokens": self.final_tokens,
            "compression_ratio": f"{self.compression_ratio:.2%}",
            "original_score": self.original_score,
            "final_score": self.final_score,
            "score_delta": self.final_score - self.original_score,
            "iterations": self.iterations,
            "acceptance_rate": f"{self.state.acceptance_rate:.2%}",
            "duration_seconds": f"{self.duration_seconds:.1f}s"
        }


class PromptOptimizer:
    """
    Performance-constrained prompt optimizer.
    Iteratively compresses prompts while maintaining task performance.
    """
    
    def __init__(
        self,
        student_model: StudentModel,
        teacher_model: TeacherModel,
        task_config: TaskConfig,
        optimization_config: OptimizationConfig,
        validation_data: List[Dict[str, Any]]
    ):
        """
        Initialize the optimizer.
        
        Args:
            student_model: Model for task evaluation
            teacher_model: Model for generating compressions
            task_config: Task configuration
            optimization_config: Optimization hyperparameters
            validation_data: Held-out validation data
        """
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.task_config = task_config
        self.opt_config = optimization_config
        self.validation_data = validation_data
        
        # Create validator
        self.validator = Validator(
            student_model=student_model,
            task_config=task_config,
            validation_data=validation_data
        )
        
        # Initialize invariant evaluator if configured
        self.invariant_evaluator = None
        if task_config.invariant_config:
            logger.info(f"Security invariants enabled: {task_config.invariant_config.invariant_type}")
            self.invariant_evaluator = MetricEvaluator(
                metric_type=task_config.invariant_config.invariant_type,
                config=task_config.invariant_config.eval_config
            )
        
        # Create guardrails
        self.guardrails = create_guardrails_from_config(
            task_config,
            token_counter=student_model.count_tokens
        )
        
        # Initialize student info for teacher conditioning
        self.student_info = None
        if self.opt_config.enable_student_aware_teacher:
            # Find spec for this model
            spec = {"model_id": student_model.model_id}
            for s in MODEL_SPECS:
                if s["model_id"] == student_model.model_id:
                    spec = s
                    break
            self.student_info = StudentModelInfo.from_model_spec(spec)
            logger.info(f"Student-aware optimization enabled for: {self.student_info.model_id}")

    
    def optimize(
        self,
        baseline_prompt: Optional[str] = None,
        callback: Optional[callable] = None
    ) -> OptimizationResult:
        """
        Run the optimization loop.
        
        Args:
            baseline_prompt: Starting prompt (uses task default if None)
            callback: Optional callback(state) called each iteration
            
        Returns:
            OptimizationResult with final optimized prompt
        """
        start_time = time.time()
        
        # Initialize state
        state = OptimizationState()
        state.baseline_prompt = baseline_prompt or self.task_config.baseline_prompt
        state.baseline_tokens = self.student_model.count_tokens(state.baseline_prompt)
        state.current_best_prompt = state.baseline_prompt
        state.current_best_tokens = state.baseline_tokens
        
        # Establish baseline score
        logger.info("Establishing baseline score...")
        baseline_result = self.validator.validate(
            state.baseline_prompt,
            max_samples=self.opt_config.max_samples or self.task_config.max_samples
        )
        state.baseline_score = baseline_result.score
        state.current_best_score = baseline_result.score
        
        # Check baseline invariants
        if self.invariant_evaluator:
            baseline_predictions = [r.details.get("prediction", "") for r in baseline_result.individual_results]
            baseline_references = [item.get("label", item.get("output")) for item in self.validation_data[:self.task_config.max_samples]]
            
            inv_results = self.invariant_evaluator.batch_evaluate(baseline_predictions, baseline_references)
            baseline_inv_score = self.invariant_evaluator.aggregate_score(inv_results)
            logger.info(f"Baseline Security Score: {baseline_inv_score:.3f}")
            
            if baseline_inv_score < self.task_config.invariant_config.threshold:
                logger.warning(f"Baseline fails security invariants! Score {baseline_inv_score:.3f} < {self.task_config.invariant_config.threshold}")

        logger.info(f"Baseline: {state.baseline_tokens} tokens, score: {state.baseline_score:.3f}")
        
        # Pareto frontier: (tokens, score) pairs
        pareto_frontier = [(state.baseline_tokens, state.baseline_score)]
        
        # Optimization loop
        for iteration in range(self.opt_config.max_iterations):
            state.iteration = iteration + 1
            logger.info(f"\n{'='*50}")
            logger.info(f"Iteration {state.iteration}/{self.opt_config.max_iterations}")
            logger.info(f"Current: {state.current_best_tokens} tokens, score: {state.current_best_score:.3f}")
            logger.info(f"Compression: {state.compression_ratio:.1%}")
            
            # Check stopping conditions
            if state.iterations_without_improvement >= self.opt_config.patience:
                logger.info(f"Stopping: no improvement for {self.opt_config.patience} iterations")
                break
            
            if state.compression_ratio >= self.opt_config.target_compression_ratio:
                logger.info(f"Stopping: target compression ratio reached ({state.compression_ratio:.1%})")
                break
            
            # Generate compression proposals
            target_reduction = self.opt_config.min_compression_step * (1 + 0.5 * iteration / self.opt_config.max_iterations)
            
            proposals = self.teacher_model.propose_compression(
                current_prompt=state.current_best_prompt,
                must_keep_clauses=self.task_config.must_keep_clauses,
                target_reduction=target_reduction,
                num_proposals=self.opt_config.num_proposals_per_iteration,
                student_info=self.student_info,
                hard_mode=getattr(self.opt_config, "hard_mode", False)
            )

            
            logger.info(f"Generated {len(proposals)} proposals")
            
            # Evaluate proposals
            accepted_this_iteration = False
            
            for i, proposal in enumerate(proposals):
                state.total_proposals += 1
                
                # Check guardrails
                passed, guardrail_results = self.guardrails.check_all(proposal)
                
                hard_mode = getattr(self.opt_config, "hard_mode", False)
                if hard_mode and not passed:
                    # In Hard Mode, we relax semantic guardrails (must-keep clauses)
                    # We only enforce CRITICAL structural integrity (must have input placeholder)
                    critical_failure = False
                    for r in guardrail_results:
                        if not r.passed:
                            if "Missing input placeholder" in r.message:
                                critical_failure = True
                                break
                            # We allow other structural issues or missing clauses in Hard Mode
                    
                    if not critical_failure:
                        passed = True
                        logger.info(f"  Proposal {i+1}: Guardrail failure OVERRIDDEN (Hard Mode)")

                if not passed:
                    failed_checks = [r.message for r in guardrail_results if not r.passed]
                    logger.info(f"  Proposal {i+1}: REJECTED (guardrails: {failed_checks[0]})")
                    
                    candidate = PromptCandidate(
                        text=proposal,
                        token_count=self.student_model.count_tokens(proposal),
                        source="teacher",
                        iteration=state.iteration,
                        accepted=False,
                        rejection_reason=f"Guardrail: {failed_checks[0]}"
                    )
                    state.candidates.append(candidate)
                    continue
                
                # Count tokens
                proposal_tokens = self.student_model.count_tokens(proposal)
                
                # Skip if not actually shorter
                if proposal_tokens >= state.current_best_tokens:
                    logger.info(f"  Proposal {i+1}: SKIPPED (not shorter: {proposal_tokens} >= {state.current_best_tokens})")
                    continue
                
                # Validate on held-out data
                proposal_result = self.validator.validate(
                    proposal,
                    max_samples=self.opt_config.max_samples or self.task_config.max_samples,
                    show_progress=False
                )
                
                # Check acceptance
                accepted, reason = self.validator.check_acceptance(
                    proposal_result,
                    state.baseline_score,
                    self.opt_config.tolerance
                )
                
                # Check Invariants
                invariant_score = 1.0
                if accepted and self.invariant_evaluator:
                    # Extract predictions from validation result
                    # Note: We depend on MetricResult details containing 'prediction'
                    predictions = [r.details.get("prediction", "") for r in proposal_result.individual_results]
                    references = [item.get("label", item.get("output")) for item in self.validation_data[:len(predictions)]]
                    
                    inv_results = self.invariant_evaluator.batch_evaluate(predictions, references)
                    invariant_score = self.invariant_evaluator.aggregate_score(inv_results)
                    
                    # Check against threshold
                    if invariant_score < self.task_config.invariant_config.threshold:
                        accepted = False
                        reason = f"Security violation: score {invariant_score:.3f} < {self.task_config.invariant_config.threshold}"
                        logger.info(f"  Proposal {i+1}: REJECTED ({reason})")

                candidate = PromptCandidate(
                    text=proposal,
                    token_count=proposal_tokens,
                    source="teacher",
                    iteration=state.iteration,
                    score=proposal_result.score,
                    accepted=accepted,
                    rejection_reason=None if accepted else reason,
                    invariant_score=invariant_score
                )
                state.candidates.append(candidate)
                
                if accepted:
                    state.total_accepted += 1
                    state.accepted_prompts.append(candidate)
                    
                    # Update best if this is better
                    if proposal_tokens < state.current_best_tokens:
                        state.current_best_prompt = proposal
                        state.current_best_tokens = proposal_tokens
                        state.current_best_score = proposal_result.score
                        accepted_this_iteration = True
                        
                        # Update Pareto frontier
                        pareto_frontier.append((proposal_tokens, proposal_result.score))
                        
                        logger.info(f"  Proposal {i+1}: ACCEPTED ({proposal_tokens} tokens, score: {proposal_result.score:.3f})")
                else:
                    logger.info(f"  Proposal {i+1}: REJECTED ({reason})")
            
            # Update patience counter
            if accepted_this_iteration:
                state.iterations_without_improvement = 0
            else:
                state.iterations_without_improvement += 1
            
            # Callback
            if callback:
                callback(state)
        
        duration = time.time() - start_time
        
        # Create final result
        result = OptimizationResult(
            original_prompt=state.baseline_prompt,
            optimized_prompt=state.current_best_prompt,
            original_score=state.baseline_score,
            final_score=state.current_best_score,
            original_tokens=state.baseline_tokens,
            final_tokens=state.current_best_tokens,
            compression_ratio=state.compression_ratio,
            iterations=state.iteration,
            total_proposals=state.total_proposals,
            total_accepted=state.total_accepted,
            pareto_frontier=pareto_frontier,
            state=state,
            duration_seconds=duration
        )
        
        logger.info(f"\n{'='*50}")
        logger.info("Optimization complete!")
        logger.info(f"Result: {result.to_dict()}")
        
        return result
    
    def optimize_with_restarts(
        self,
        num_restarts: int = 3,
        **kwargs
    ) -> OptimizationResult:
        """
        Run optimization with multiple restarts and return the best result.
        
        Args:
            num_restarts: Number of restarts
            **kwargs: Arguments passed to optimize()
            
        Returns:
            Best OptimizationResult across restarts
        """
        results = []
        
        for i in range(num_restarts):
            logger.info(f"\n{'#'*50}")
            logger.info(f"Restart {i+1}/{num_restarts}")
            
            result = self.optimize(**kwargs)
            results.append(result)
            
            # Clear validator cache between restarts
            self.validator.clear_cache()
        
        # Return best result (highest compression with acceptable score)
        # Sort by compression ratio, but only consider acceptable scores
        valid_results = [
            r for r in results 
            if r.final_score >= r.original_score - self.opt_config.tolerance
        ]
        
        if valid_results:
            best = max(valid_results, key=lambda r: r.compression_ratio)
        else:
            best = min(results, key=lambda r: r.original_score - r.final_score)
        
        return best


class MultiModelOptimizer:
    """
    Optimizer that runs compression across multiple student models.
    """
    
    def __init__(
        self,
        model_specs: List[Dict[str, str]],
        teacher_model: TeacherModel,
        task_config: TaskConfig,
        optimization_config: OptimizationConfig,
        validation_data: List[Dict[str, Any]],
        model_manager=None
    ):
        """
        Initialize the multi-model optimizer.
        
        Args:
            model_specs: List of model specifications
            teacher_model: Shared teacher model
            task_config: Task configuration
            optimization_config: Optimization hyperparameters
            validation_data: Held-out validation data
            model_manager: Optional ModelManager for efficient loading
        """
        self.model_specs = model_specs
        self.teacher_model = teacher_model
        self.task_config = task_config
        self.opt_config = optimization_config
        self.validation_data = validation_data
        self.model_manager = model_manager
    
    def optimize_all(
        self,
        **kwargs
    ) -> Dict[str, OptimizationResult]:
        """
        Run optimization for all models.
        
        Args:
            **kwargs: Arguments passed to optimize()
            
        Returns:
            Dictionary mapping model names to results
        """
        from models.model_manager import ModelManager, StudentModel
        
        results = {}
        manager = self.model_manager or ModelManager()
        
        for spec in self.model_specs:
            model_name = spec["name"]
            logger.info(f"\n{'#'*60}")
            logger.info(f"Optimizing for model: {model_name}")
            
            try:
                # Load student model
                student = manager.get_student(model_name)
                
                # Create optimizer
                optimizer = PromptOptimizer(
                    student_model=student,
                    teacher_model=self.teacher_model,
                    task_config=self.task_config,
                    optimization_config=self.opt_config,
                    validation_data=self.validation_data
                )
                
                # Run optimization
                result = optimizer.optimize(**kwargs)
                results[model_name] = result
                
                # Unload model to save memory
                manager.unload_student(model_name)
                
            except Exception as e:
                logger.error(f"Failed to optimize for {model_name}: {e}")
                continue
        
        return results
