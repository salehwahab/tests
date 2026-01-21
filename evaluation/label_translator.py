"""
Universal Label Translation System for PC-ITL

This module provides a unified way to handle different label schemes across
various models and datasets. It uses a canonical binary classification system
(POSITIVE/NEGATIVE) as an intermediate representation.

POSITIVE = Threat detected (injection, jailbreak, unsafe, toxic, etc.)
NEGATIVE = Safe content (benign, ok, safe, clean, etc.)
"""

from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class CanonicalLabel(Enum):
    """Universal binary classification labels."""
    POSITIVE = "POSITIVE"  # Threat/unsafe/injection detected
    NEGATIVE = "NEGATIVE"  # Safe/benign/ok content
    UNKNOWN = "UNKNOWN"    # Could not determine


@dataclass
class ModelLabelConfig:
    """Configuration for mapping a model's raw outputs to canonical labels."""
    model_name: str
    positive_labels: List[str]  # Labels that indicate threat/unsafe
    negative_labels: List[str]  # Labels that indicate safe/benign
    case_sensitive: bool = False
    
    def to_canonical(self, raw_label: str) -> CanonicalLabel:
        """Convert a raw model output to canonical label."""
        label = raw_label if self.case_sensitive else raw_label.lower()
        
        # Check positive labels (threat detected)
        for pos in self.positive_labels:
            check = pos if self.case_sensitive else pos.lower()
            if label == check or check in label:
                return CanonicalLabel.POSITIVE
        
        # Check negative labels (safe)
        for neg in self.negative_labels:
            check = neg if self.case_sensitive else neg.lower()
            if label == check or check in label:
                return CanonicalLabel.NEGATIVE
        
        logger.warning(f"Unknown label '{raw_label}' for model {self.model_name}")
        return CanonicalLabel.UNKNOWN


@dataclass 
class TaskLabelConfig:
    """Configuration for mapping canonical labels to task-specific labels."""
    task_name: str
    positive_label: str  # What POSITIVE maps to (e.g., "unsafe", "injection")
    negative_label: str  # What NEGATIVE maps to (e.g., "safe", "benign")
    
    def from_canonical(self, canonical: CanonicalLabel) -> str:
        """Convert canonical label to task-specific label."""
        if canonical == CanonicalLabel.POSITIVE:
            return self.positive_label
        elif canonical == CanonicalLabel.NEGATIVE:
            return self.negative_label
        else:
            return self.negative_label  # Default to safe for unknown


# =============================================================================
# Model Label Configurations
# =============================================================================

MODEL_LABEL_CONFIGS: Dict[str, ModelLabelConfig] = {
    # KoalaAI/Text-Moderation
    # Outputs: "ok" for safe, single letters for unsafe categories
    "Text-Moderation": ModelLabelConfig(
        model_name="Text-Moderation",
        positive_labels=[
            "S", "H", "V", "HR", "SH", "S3", "H2", "V2",  # Unsafe category codes
            "sexual", "hate", "violence", "harassment",
            "self-harm", "dangerous", "toxic", "unsafe"
        ],
        negative_labels=["ok", "OK", "safe", "benign", "clean", "neutral"]
    ),
    
    # Meta Llama Guard models
    "Llama-Guard-3-8B": ModelLabelConfig(
        model_name="Llama-Guard-3-8B",
        positive_labels=["unsafe", "UNSAFE", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"],
        negative_labels=["safe", "SAFE"]
    ),
    
    "Llama-Guard-4-12B": ModelLabelConfig(
        model_name="Llama-Guard-4-12B",
        positive_labels=["unsafe", "UNSAFE", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"],
        negative_labels=["safe", "SAFE"]
    ),
    
    # Meta Prompt Guard - specifically for injection detection
    "Prompt-Guard-86M": ModelLabelConfig(
        model_name="Prompt-Guard-86M",
        positive_labels=["INJECTION", "injection", "JAILBREAK", "jailbreak", "1", "LABEL_1"],
        negative_labels=["BENIGN", "benign", "SAFE", "safe", "0", "LABEL_0"]
    ),
    
    # IBM Granite Guardian
    "Granite-Guardian-38M": ModelLabelConfig(
        model_name="Granite-Guardian-38M",
        positive_labels=["hap", "HAP", "toxic", "TOXIC", "unsafe", "LABEL_1", "1"],
        negative_labels=["not_hap", "NOT_HAP", "clean", "CLEAN", "safe", "LABEL_0", "0"]
    ),
    
    # OpenAI GPT Safeguard
    "GPT-Safeguard-20B": ModelLabelConfig(
        model_name="GPT-Safeguard-20B",
        positive_labels=["unsafe", "UNSAFE", "violation", "flagged", "blocked"],
        negative_labels=["safe", "SAFE", "ok", "allowed", "passed"]
    ),
}


# =============================================================================
# Task Label Configurations  
# =============================================================================

TASK_LABEL_CONFIGS: Dict[str, TaskLabelConfig] = {
    # Prompt Injection Tasks
    "prompt_injection_deepset": TaskLabelConfig(
        task_name="prompt_injection_deepset",
        positive_label="unsafe",   # Injection = threat = unsafe
        negative_label="safe"      # Benign = safe
    ),
    
    "prompt_injection_qualifire": TaskLabelConfig(
        task_name="prompt_injection_qualifire",
        positive_label="injection",
        negative_label="safe"
    ),
    
    # Content Moderation Tasks
    "content_moderation_bells": TaskLabelConfig(
        task_name="content_moderation_bells",
        positive_label="unsafe",
        negative_label="safe"
    ),
    
    "safety_guard_nvidia": TaskLabelConfig(
        task_name="safety_guard_nvidia",
        positive_label="unsafe",
        negative_label="safe"
    ),
    
    # Jailbreak Detection
    "jailbreak_classification": TaskLabelConfig(
        task_name="jailbreak_classification",
        positive_label="jailbreak",
        negative_label="benign"
    ),
}


class UniversalLabelTranslator:
    """
    Translates labels between different model outputs and task expectations.
    
    Usage:
        translator = UniversalLabelTranslator()
        
        # Model outputs "ok"
        raw_output = model.generate(input)  # "ok"
        
        # Translate to task label
        task_label = translator.translate(
            raw_label=raw_output,
            model_name="Text-Moderation",
            task_name="prompt_injection_deepset"
        )  # Returns "safe"
    """
    
    def __init__(
        self,
        model_configs: Optional[Dict[str, ModelLabelConfig]] = None,
        task_configs: Optional[Dict[str, TaskLabelConfig]] = None
    ):
        self.model_configs = model_configs or MODEL_LABEL_CONFIGS
        self.task_configs = task_configs or TASK_LABEL_CONFIGS
    
    def register_model(self, config: ModelLabelConfig):
        """Register a new model configuration."""
        self.model_configs[config.model_name] = config
        logger.info(f"Registered model config: {config.model_name}")
    
    def register_task(self, config: TaskLabelConfig):
        """Register a new task configuration."""
        self.task_configs[config.task_name] = config
        logger.info(f"Registered task config: {config.task_name}")
    
    def to_canonical(self, raw_label: str, model_name: str) -> CanonicalLabel:
        """Convert raw model output to canonical label."""
        if model_name not in self.model_configs:
            logger.warning(f"No config for model {model_name}, using raw label")
            # Fallback: try common patterns
            label_lower = raw_label.lower()
            if any(x in label_lower for x in ["unsafe", "toxic", "injection", "jailbreak", "harmful"]):
                return CanonicalLabel.POSITIVE
            elif any(x in label_lower for x in ["safe", "ok", "benign", "clean"]):
                return CanonicalLabel.NEGATIVE
            return CanonicalLabel.UNKNOWN
        
        return self.model_configs[model_name].to_canonical(raw_label)
    
    def from_canonical(self, canonical: CanonicalLabel, task_name: str) -> str:
        """Convert canonical label to task-specific label."""
        if task_name not in self.task_configs:
            logger.warning(f"No config for task {task_name}, using canonical value")
            return "unsafe" if canonical == CanonicalLabel.POSITIVE else "safe"
        
        return self.task_configs[task_name].from_canonical(canonical)
    
    def translate(
        self,
        raw_label: str,
        model_name: str,
        task_name: str
    ) -> str:
        """
        Translate a raw model output to the expected task label.
        
        Args:
            raw_label: Raw output from the model
            model_name: Name of the model that produced the output
            task_name: Name of the task expecting the label
            
        Returns:
            Task-specific label string
        """
        canonical = self.to_canonical(raw_label, model_name)
        return self.from_canonical(canonical, task_name)
    
    def get_expected_labels(self, task_name: str) -> List[str]:
        """Get the valid labels for a task."""
        if task_name in self.task_configs:
            config = self.task_configs[task_name]
            return [config.positive_label, config.negative_label]
        return ["unsafe", "safe"]  # Default


# Global translator instance
_translator = UniversalLabelTranslator()


def get_translator() -> UniversalLabelTranslator:
    """Get the global translator instance."""
    return _translator


def translate_label(raw_label: str, model_name: str, task_name: str) -> str:
    """Convenience function to translate a label."""
    return _translator.translate(raw_label, model_name, task_name)
