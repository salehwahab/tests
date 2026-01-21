"""
Reproducibility utilities for PC-ITL
Seeding, caching, and determinism controls.
"""

import os
import random
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    if HAS_NUMPY:
        np.random.seed(seed)
    
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # For deterministic behavior (may impact performance)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    logger.info(f"Set random seed: {seed}")


def ensure_reproducibility(seed: int = 42):
    """
    Ensure full reproducibility by setting all seeds and environment variables.
    
    Args:
        seed: Random seed value
    """
    set_seed(seed)
    
    # Set environment variables for reproducibility
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    if HAS_TORCH:
        torch.use_deterministic_algorithms(True, warn_only=True)
    
    logger.info("Reproducibility settings applied")


@dataclass
class CacheEntry:
    """Entry in the response cache."""
    key: str
    value: str
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class ResponseCache:
    """
    Cache for model responses to avoid redundant API calls.
    Supports both in-memory and file-based persistence.
    """
    
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        max_memory_entries: int = 1000,
        persist: bool = True
    ):
        """
        Initialize the cache.
        
        Args:
            cache_dir: Directory for persistent cache
            max_memory_entries: Maximum in-memory entries
            persist: Whether to persist to disk
        """
        self._memory_cache: Dict[str, CacheEntry] = {}
        self.max_memory_entries = max_memory_entries
        self.persist = persist
        
        if cache_dir:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_dir = None
        
        self._hits = 0
        self._misses = 0
    
    def _make_key(self, prompt: str, model: str = "", **kwargs) -> str:
        """Create a cache key from prompt and parameters."""
        key_data = {
            "prompt": prompt,
            "model": model,
            **kwargs
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    def get(
        self,
        prompt: str,
        model: str = "",
        **kwargs
    ) -> Optional[str]:
        """
        Get a cached response.
        
        Args:
            prompt: Input prompt
            model: Model identifier
            **kwargs: Additional parameters
            
        Returns:
            Cached response or None
        """
        key = self._make_key(prompt, model, **kwargs)
        
        # Check memory cache
        if key in self._memory_cache:
            self._hits += 1
            return self._memory_cache[key].value
        
        # Check file cache
        if self.cache_dir:
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                try:
                    with open(cache_file, 'r') as f:
                        entry = json.load(f)
                        self._memory_cache[key] = CacheEntry(**entry)
                        self._hits += 1
                        return entry["value"]
                except Exception as e:
                    logger.warning(f"Failed to load cache entry: {e}")
        
        self._misses += 1
        return None
    
    def set(
        self,
        prompt: str,
        response: str,
        model: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Store a response in the cache.
        
        Args:
            prompt: Input prompt
            response: Model response
            model: Model identifier
            metadata: Optional metadata
            **kwargs: Additional parameters
        """
        key = self._make_key(prompt, model, **kwargs)
        
        entry = CacheEntry(
            key=key,
            value=response,
            timestamp=datetime.now().isoformat(),
            metadata=metadata or {}
        )
        
        # Store in memory
        if len(self._memory_cache) >= self.max_memory_entries:
            # Evict oldest entry
            oldest_key = next(iter(self._memory_cache))
            del self._memory_cache[oldest_key]
        
        self._memory_cache[key] = entry
        
        # Persist to disk
        if self.persist and self.cache_dir:
            cache_file = self.cache_dir / f"{key}.json"
            try:
                with open(cache_file, 'w') as f:
                    json.dump({
                        "key": entry.key,
                        "value": entry.value,
                        "timestamp": entry.timestamp,
                        "metadata": entry.metadata
                    }, f)
            except Exception as e:
                logger.warning(f"Failed to persist cache entry: {e}")
    
    def clear(self):
        """Clear all cache entries."""
        self._memory_cache.clear()
        self._hits = 0
        self._misses = 0
        
        if self.cache_dir:
            for cache_file in self.cache_dir.glob("*.json"):
                try:
                    cache_file.unlink()
                except Exception:
                    pass
        
        logger.info("Cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0.0,
            "memory_entries": len(self._memory_cache),
            "persistent": self.persist
        }
    
    def __contains__(self, key: str) -> bool:
        return key in self._memory_cache


class ReproducibilityContext:
    """
    Context manager for reproducible experiments.
    Ensures seeding and captures environment state.
    """
    
    def __init__(self, seed: int = 42, capture_env: bool = True):
        """
        Initialize the context.
        
        Args:
            seed: Random seed
            capture_env: Whether to capture environment info
        """
        self.seed = seed
        self.capture_env = capture_env
        self.env_info: Dict[str, Any] = {}
    
    def __enter__(self):
        """Enter the reproducibility context."""
        ensure_reproducibility(self.seed)
        
        if self.capture_env:
            self.env_info = self._capture_environment()
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context."""
        pass
    
    def _capture_environment(self) -> Dict[str, Any]:
        """Capture environment information for reproducibility."""
        import sys
        import platform
        
        env = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "seed": self.seed,
            "timestamp": datetime.now().isoformat()
        }
        
        if HAS_TORCH:
            env["torch_version"] = torch.__version__
            env["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                env["cuda_version"] = torch.version.cuda
                env["gpu_count"] = torch.cuda.device_count()
        
        if HAS_NUMPY:
            env["numpy_version"] = np.__version__
        
        try:
            import transformers
            env["transformers_version"] = transformers.__version__
        except ImportError:
            pass
        
        return env
    
    def save_config(self, path: str):
        """Save environment info to file."""
        with open(path, 'w') as f:
            json.dump(self.env_info, f, indent=2)
