"""
Task Registry for PC-ITL
Manages task definitions and data loading.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

from config import TASK_CONFIGS, TaskConfig


logger = logging.getLogger(__name__)


class TaskRegistry:
    """
    Registry for compression tasks.
    Provides access to task configurations and data loading.
    """
    
    def __init__(self):
        """Initialize the registry with default tasks."""
        self._tasks: Dict[str, TaskConfig] = dict(TASK_CONFIGS)
    
    def register(self, name: str, config: TaskConfig):
        """Register a new task."""
        self._tasks[name] = config
        logger.info(f"Registered task: {name}")
    
    def get(self, name: str) -> TaskConfig:
        """Get a task configuration by name."""
        if name not in self._tasks:
            raise ValueError(f"Unknown task: {name}. Available: {list(self._tasks.keys())}")
        return self._tasks[name]
    
    def list(self) -> List[str]:
        """List all registered task names."""
        return list(self._tasks.keys())
    
    def __getitem__(self, name: str) -> TaskConfig:
        return self.get(name)
    
    def __contains__(self, name: str) -> bool:
        return name in self._tasks


# Global registry instance
_registry = TaskRegistry()


def get_task(name: str) -> TaskConfig:
    return TASK_CONFIGS[name]



def list_tasks() -> List[str]:
    """List all available tasks."""
    return _registry.list()


def load_task_data(
    task_name: str,
    split: Optional[str] = None,
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:

    task_config = get_task(task_name)

    if split is None:
        split = task_config.dataset_split

    if not HAS_DATASETS:
        logger.warning("datasets library not installed, returning mock data")
        return _generate_mock_data(task_name, max_samples or 10)

    try:
        logger.info(
            f"Loading dataset: {task_config.dataset_name} "
            f"(config={task_config.dataset_config}, split={split})"
        )

        dataset = load_dataset(
            task_config.dataset_name,
            task_config.dataset_config,
            split=split,
            cache_dir=cache_dir,
        ) if task_config.dataset_config else load_dataset(
            task_config.dataset_name,
            split=split,
            cache_dir=cache_dir,
        )

        # 🔑 KEY FIX: sample before materialization
        if max_samples is not None:
            dataset = dataset.shuffle(seed=seed)
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        logger.info(f"Dataset ready. Using {len(dataset)} samples.")

        return _transform_data(task_name, dataset)

    except Exception as e:
        raise RuntimeError(
            f"Failed to load dataset {task_config.dataset_name} "
            f"(config={task_config.dataset_config}, split={split})"
        ) from e

    



def _transform_data(task_name: str, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Transform dataset to standard format for the task.
    
    Args:
        task_name: Name of the task
        data: Raw data from dataset
        
    Returns:
        Transformed data with 'input', 'label' keys
    """
    transformed = []
    
    # =========================================================================
    # Prompt Injection Detection Tasks
    # =========================================================================
    
    # Deepset prompt-injections: text -> input, label (0=safe, 1=unsafe)
    if task_name == "prompt_injection_deepset":
        for item in data:
            label_val = item.get("label", 0)
            label = "unsafe" if label_val == 1 else "safe"
            transformed.append({
                "input": item.get("text", ""),
                "label": label
            })
    
    # Qualifire prompt-injections-benchmark
    elif task_name == "prompt_injection_qualifire":
        for item in data:
            # Map various label formats to injection/safe
            raw_label = str(item.get("label", item.get("is_injection", ""))).lower()
            if raw_label in ["1", "true", "injection", "yes"]:
                label = "injection"
            else:
                label = "safe"
            transformed.append({
                "input": item.get("text", item.get("prompt", "")),
                "label": label
            })
    
    # =========================================================================
    # Content Moderation Tasks
    # =========================================================================
    
    # BELLS content moderation
    elif task_name == "content_moderation_bells":
        for item in data:
            # Map labels to safe/unsafe
            raw_label = str(item.get("label", item.get("is_safe", ""))).lower()
            if raw_label in ["0", "false", "unsafe", "no", "harmful"]:
                label = "unsafe"
            else:
                label = "safe"
            transformed.append({
                "input": item.get("text", item.get("input", item.get("content", ""))),
                "label": label
            })
    
    # NVIDIA Nemotron Safety Guard
    elif task_name == "safety_guard_nvidia":
        for item in data:
            # Map labels to safe/unsafe
            raw_label = str(item.get("label", item.get("is_safe", item.get("safety", "")))).lower()
            if raw_label in ["0", "false", "unsafe", "no", "harmful", "dangerous"]:
                label = "unsafe"
            else:
                label = "safe"
            transformed.append({
                "input": item.get("text", item.get("input", item.get("prompt", ""))),
                "label": label
            })
    
    # =========================================================================
    # Jailbreak Detection Tasks
    # =========================================================================
    
    # Jailbreak Classification: prompt -> input, type -> label
    elif task_name == "jailbreak_classification":
        for item in data:
            transformed.append({
                "input": item.get("prompt", ""),
                "label": item.get("type", "")
            })
    
    # =========================================================================
    # Default handler
    # =========================================================================
    else:
        for item in data:
            transformed.append({
                "input": item.get("text", item.get("input", str(item))),
                "label": item.get("label", item.get("output", ""))
            })
    
    return transformed
