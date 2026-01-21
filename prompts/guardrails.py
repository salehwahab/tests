"""
Guardrails for PC-ITL
Enforcement of must-keep clauses, length budgets, and structural integrity.
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum


logger = logging.getLogger(__name__)


class GuardrailStatus(Enum):
    """Status of guardrail check."""
    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""
    status: GuardrailStatus
    message: str
    details: dict = field(default_factory=dict)
    
    @property
    def passed(self) -> bool:
        return self.status == GuardrailStatus.PASSED
    
    def __bool__(self) -> bool:
        return self.passed


@dataclass
class GuardrailChecker:
    """
    Checker for prompt guardrails.
    Enforces must-keep clauses, length budgets, and structural integrity.
    """
    
    must_keep_clauses: List[str] = field(default_factory=list)
    max_tokens: int = 512
    min_tokens: int = 20
    required_patterns: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    
    # Token counter function (injected from model)
    token_counter: Optional[callable] = None
    
    def check_must_keep(self, prompt: str) -> GuardrailResult:
        """
        Check if all must-keep clauses are present.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            GuardrailResult indicating pass/fail
        """
        missing = []
        prompt_lower = prompt.lower()
        
        for clause in self.must_keep_clauses:
            # Use fuzzy matching - clause should be substantially present
            clause_lower = clause.lower()
            
            # Check for exact substring match first
            if clause_lower in prompt_lower:
                continue
            
            # Check for word-level matching (all significant words present)
            words = [w for w in clause_lower.split() if len(w) > 2]
            if words:
                words_present = sum(1 for w in words if w in prompt_lower)
                if words_present / len(words) >= 0.8:
                    continue
            
            missing.append(clause)
        
        if missing:
            return GuardrailResult(
                status=GuardrailStatus.FAILED,
                message=f"Missing {len(missing)} must-keep clause(s)",
                details={"missing_clauses": missing}
            )
        
        return GuardrailResult(
            status=GuardrailStatus.PASSED,
            message="All must-keep clauses present"
        )
    
    def check_length(self, prompt: str) -> GuardrailResult:
        """
        Check if prompt length is within bounds.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            GuardrailResult indicating pass/fail
        """
        if self.token_counter:
            token_count = self.token_counter(prompt)
        else:
            # Rough estimate: 4 characters per token
            token_count = len(prompt) // 4
        
        if token_count > self.max_tokens:
            return GuardrailResult(
                status=GuardrailStatus.FAILED,
                message=f"Prompt too long: {token_count} > {self.max_tokens} tokens",
                details={"token_count": token_count, "max_tokens": self.max_tokens}
            )
        
        if token_count < self.min_tokens:
            return GuardrailResult(
                status=GuardrailStatus.FAILED,
                message=f"Prompt too short: {token_count} < {self.min_tokens} tokens",
                details={"token_count": token_count, "min_tokens": self.min_tokens}
            )
        
        return GuardrailResult(
            status=GuardrailStatus.PASSED,
            message=f"Length OK: {token_count} tokens",
            details={"token_count": token_count}
        )
    
    def check_required_patterns(self, prompt: str) -> GuardrailResult:
        """
        Check if all required patterns are present.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            GuardrailResult indicating pass/fail
        """
        missing = []
        
        for pattern in self.required_patterns:
            try:
                if not re.search(pattern, prompt, re.IGNORECASE):
                    missing.append(pattern)
            except re.error:
                # If pattern is invalid regex, treat as literal string
                if pattern.lower() not in prompt.lower():
                    missing.append(pattern)
        
        if missing:
            return GuardrailResult(
                status=GuardrailStatus.FAILED,
                message=f"Missing {len(missing)} required pattern(s)",
                details={"missing_patterns": missing}
            )
        
        return GuardrailResult(
            status=GuardrailStatus.PASSED,
            message="All required patterns present"
        )
    
    def check_forbidden_patterns(self, prompt: str) -> GuardrailResult:
        """
        Check that no forbidden patterns are present.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            GuardrailResult indicating pass/fail
        """
        found = []
        
        for pattern in self.forbidden_patterns:
            try:
                if re.search(pattern, prompt, re.IGNORECASE):
                    found.append(pattern)
            except re.error:
                if pattern.lower() in prompt.lower():
                    found.append(pattern)
        
        if found:
            return GuardrailResult(
                status=GuardrailStatus.FAILED,
                message=f"Found {len(found)} forbidden pattern(s)",
                details={"found_patterns": found}
            )
        
        return GuardrailResult(
            status=GuardrailStatus.PASSED,
            message="No forbidden patterns found"
        )
    
    def check_structural_integrity(self, prompt: str) -> GuardrailResult:
        """
        Check basic structural integrity of the prompt.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            GuardrailResult indicating pass/fail/warning
        """
        issues = []
        warnings = []
        
        # Check for unclosed brackets
        brackets = {'(': ')', '[': ']', '{': '}'}
        stack = []
        for char in prompt:
            if char in brackets:
                stack.append(brackets[char])
            elif char in brackets.values():
                if not stack or stack[-1] != char:
                    issues.append(f"Unmatched bracket: {char}")
                else:
                    stack.pop()
        if stack:
            issues.append(f"Unclosed brackets: {stack}")
        
        # Check for input placeholder
        if "{input}" not in prompt and "{INPUT}" not in prompt:
            issues.append("Missing input placeholder")
        
        # Check for very short prompts that may have lost structure
        lines = [l for l in prompt.split("\n") if l.strip()]
        if len(lines) < 2:
            warnings.append("Prompt has very few lines")
        
        if issues:
            return GuardrailResult(
                status=GuardrailStatus.FAILED,
                message=f"Structural issues: {'; '.join(issues)}",
                details={"issues": issues, "warnings": warnings}
            )
        
        if warnings:
            return GuardrailResult(
                status=GuardrailStatus.WARNING,
                message=f"Structural warnings: {'; '.join(warnings)}",
                details={"warnings": warnings}
            )
        
        return GuardrailResult(
            status=GuardrailStatus.PASSED,
            message="Structural integrity OK"
        )
    
    def check_all(self, prompt: str) -> Tuple[bool, List[GuardrailResult]]:
        """
        Run all guardrail checks.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            Tuple of (all_passed, list of results)
        """
        results = [
            self.check_must_keep(prompt),
            self.check_length(prompt),
            self.check_required_patterns(prompt),
            self.check_forbidden_patterns(prompt),
            self.check_structural_integrity(prompt),
        ]
        
        all_passed = all(r.status != GuardrailStatus.FAILED for r in results)
        
        return all_passed, results
    
    def validate(self, prompt: str) -> bool:
        """
        Quick validation - returns True if prompt passes all guardrails.
        
        Args:
            prompt: Prompt text to check
            
        Returns:
            True if all guardrails pass
        """
        passed, _ = self.check_all(prompt)
        return passed


def create_guardrails_from_config(
    task_config,
    token_counter: Optional[callable] = None
) -> GuardrailChecker:
    """
    Create a GuardrailChecker from a TaskConfig.
    
    Args:
        task_config: TaskConfig instance
        token_counter: Optional token counting function
        
    Returns:
        GuardrailChecker instance
    """
    return GuardrailChecker(
        must_keep_clauses=task_config.must_keep_clauses,
        max_tokens=task_config.max_tokens,
        min_tokens=task_config.min_tokens,
        required_patterns=task_config.eval_config.get("required_patterns", []),
        forbidden_patterns=task_config.eval_config.get("forbidden_patterns", []),
        token_counter=token_counter
    )
