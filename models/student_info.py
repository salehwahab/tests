"""
Student Model Information
Extracts metadata about student models to condition teacher proposals.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class StudentModelInfo:
    """Metadata about the student model for teacher conditioning."""
    model_family: str          # "gemma", "llama", "qwen", "mistral", etc.
    parameter_scale: str       # "tiny" (<2B), "small" (2-4B), "medium" (4-8B)
    known_weaknesses: List[str]  # e.g., ["long_reasoning", "structured_output"]
    model_id: str              # Full model identifier
    
    @classmethod
    def from_model_spec(cls, spec: Dict[str, str]) -> "StudentModelInfo":
        """
        Create info from a model specification dictionary.
        
        Args:
            spec: Dictionary containing "model_id" and "name"
            
        Returns:
            StudentModelInfo instance
        """
        model_id = spec["model_id"]
        model_name = spec.get("name", model_id).lower()
        model_id_lower = model_id.lower()
        
        # Detect family
        family = "unknown"
        if "gemma" in model_id_lower: family = "gemma"
        elif "llama" in model_id_lower: family = "llama"
        elif "qwen" in model_id_lower: family = "qwen"
        elif "mistral" in model_id_lower: family = "mistral"
        elif "deepseek" in model_id_lower: family = "deepseek"
        elif "olmo" in model_id_lower: family = "olmo"
        elif "phi" in model_id_lower: family = "phi"
        
        # Detect scale
        scale = "medium" # default to ~7B range
        if "1b" in model_id_lower or "1.5b" in model_id_lower or "1.1b" in model_id_lower:
            scale = "tiny"
        elif "2b" in model_id_lower or "3b" in model_id_lower:
            scale = "small"
        elif "7b" in model_id_lower or "8b" in model_id_lower:
            scale = "medium"
        elif "13b" in model_id_lower or "14b" in model_id_lower:
            scale = "large"
            
        # Determine known weaknesses
        weaknesses = cls._get_known_weaknesses(family, scale)
        
        return cls(
            model_family=family,
            parameter_scale=scale,
            known_weaknesses=weaknesses,
            model_id=model_id
        )
    
    @staticmethod
    def _get_known_weaknesses(family: str, scale: str) -> List[str]:
        """Map family/scale to known weaknesses."""
        weaknesses = []
        
        # Scale-based weaknesses
        if scale == "tiny":
            weaknesses.extend([
                "maintaining complex contexts", 
                "following multi-step instructions", 
                "generating valid complex JSON"
            ])
        elif scale == "small":
            weaknesses.extend([
                "subtle reasoning chains",
                "strict format adherence over long contexts"
            ])
            
        # Family-based weaknesses and tendencies
        if family == "gemma":
            weaknesses.append("tendency to be overly verbose")
        elif family == "llama":
            weaknesses.append("needs explicit format delimiters")
        elif family == "mistral":
            weaknesses.append("can be terse")
            
        return weaknesses
    
    def to_teacher_context(self) -> str:
        """Format for inclusion in teacher prompt."""
        weakness_str = "\n".join(f"- {w}" for w in self.known_weaknesses)
        
        return f"""STUDENT MODEL PROFILE:
- Family: {self.model_family}
- Scale: {self.parameter_scale}
- Identifier: {self.model_id}

KNOWN CHALLENGES FOR THIS STUDENT:
{weakness_str if weakness_str else "- None specifically identified"}

OPTIMIZATION STRATEGY:
- Tailor the compression to be robust for a {self.parameter_scale} {self.model_family} model.
- Avoid compressions that trigger the above weaknesses."""
