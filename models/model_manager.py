"""
Model Manager for PC-ITL
Handles loading and inference for both student (local) and teacher (remote) models.
"""

import os
import logging
from typing import Optional, List, Dict, Any
from abc import ABC, abstractmethod

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI

try:
    from huggingface_hub import InferenceClient
    HAS_HF_INFERENCE = True
except ImportError:
    HAS_HF_INFERENCE = False

from config import TeacherConfig, MODEL_SPECS
from models.student_info import StudentModelInfo



logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for models."""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response for the given prompt."""
        pass
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in the given text."""
        pass


class HFInferenceModel(BaseModel):
    """
    Model wrapper for HuggingFace Inference API.
    Calls moderation models via API without downloading them locally.
    """
    
    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
    ):
        """
        Initialize the HF Inference API model.
        
        Args:
            model_id: HuggingFace model identifier
            api_key: HuggingFace API token (uses HF_TOKEN env var if not provided)
        """
        if not HAS_HF_INFERENCE:
            raise ImportError("huggingface_hub is required for API inference. Install with: pip install huggingface_hub")
        
        self.model_id = model_id
        self.api_key = api_key or os.getenv("HF_TOKEN")
        
        if not self.api_key:
            logger.warning("No HF_TOKEN found. Some models may not be accessible.")
        
        self.client = InferenceClient(token=self.api_key)
        logger.info(f"HF Inference API initialized for model: {model_id}")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """
        Generate a response using HuggingFace Inference API.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 for deterministic)
            
        Returns:
            Generated response text
        """
        try:
            response = self.client.text_generation(
                prompt,
                model=self.model_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
            )
            return response.strip()
        except Exception as e:
            logger.error(f"HF Inference API error for {self.model_id}: {e}")
            raise
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count (4 chars per token approximation)."""
        return len(text) // 4
    
    def batch_generate(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[str]:
        """Generate responses for multiple prompts."""
        responses = []
        for prompt in prompts:
            response = self.generate(prompt, **kwargs)
            responses.append(response)
        return responses


class HFTextClassificationModel(BaseModel):
    """
    Model wrapper for HuggingFace Inference API using text-classification task.
    Used for moderation models that output class labels (e.g., safe/unsafe, toxic/benign).
    """
    
    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
        label_mapping: Optional[Dict[str, str]] = None,
        model_name: Optional[str] = None,
    ):
        """
        Initialize the HF Text Classification model.
        
        Args:
            model_id: HuggingFace model identifier
            api_key: HuggingFace API token (uses HF_TOKEN env var if not provided)
            label_mapping: Optional mapping to normalize labels (e.g., {"LABEL_0": "safe", "LABEL_1": "unsafe"})
            model_name: Optional model name for translator lookup (defaults to extracting from model_id)
        """
        if not HAS_HF_INFERENCE:
            raise ImportError("huggingface_hub is required for API inference. Install with: pip install huggingface_hub")
        
        self.model_id = model_id
        self.model_name = model_name or model_id.split("/")[-1]
        self.api_key = api_key or os.getenv("HF_TOKEN")
        self.label_mapping = label_mapping or {}
        
        if not self.api_key:
            logger.warning("No HF_TOKEN found. Some models may not be accessible.")
        
        self.client = InferenceClient(token=self.api_key)
        logger.info(f"HF Text Classification API initialized for model: {model_id}")
    
    def generate(
        self,
        prompt: str,
        **kwargs
    ) -> str:
        """
        Classify text using HuggingFace Inference API.
        
        Args:
            prompt: Input text to classify
            
        Returns:
            Classification label as string (the label with highest score)
            The label is translated using the UniversalLabelTranslator.
        """
        try:
            # Import translator
            from evaluation.label_translator import get_translator, CanonicalLabel
            
            # Text classification returns list of label/score pairs
            results = self.client.text_classification(
                prompt,
                model=self.model_id,
            )
            
            # Results is typically a list of [{"label": "...", "score": 0.99}, ...]
            # Get the top prediction (highest score)
            raw_label = ""
            if results:
                if isinstance(results, list) and len(results) > 0:
                    top_result = max(results, key=lambda x: x.get("score", 0))
                    raw_label = top_result.get("label", "")
                else:
                    # Handle case where results is a single dict
                    raw_label = results.get("label", str(results))
            
            # Apply custom label mapping if provided
            raw_label = self.label_mapping.get(raw_label, raw_label)
            
            # Use universal translator to convert to canonical form
            # Then return as safe/unsafe (the universal output format)
            translator = get_translator()
            
            # Extract model name from model_id for translator lookup
            model_name = self.model_name if hasattr(self, 'model_name') else None
            if model_name is None:
                # Try to find model name from MODEL_SPECS
                for spec in MODEL_SPECS:
                    if spec["model_id"] == self.model_id:
                        model_name = spec["name"]
                        break
                if model_name is None:
                    model_name = self.model_id.split("/")[-1]
            
            # Translate to canonical then to universal safe/unsafe
            canonical = translator.to_canonical(raw_label, model_name)
            if canonical == CanonicalLabel.POSITIVE:
                return "unsafe"
            elif canonical == CanonicalLabel.NEGATIVE:
                return "safe"
            else:
                # Unknown label - log and return raw
                logger.warning(f"Unknown label '{raw_label}' from {model_name}, returning as-is")
                return raw_label.lower() if raw_label else ""
            
        except Exception as e:
            logger.error(f"HF Text Classification API error for {self.model_id}: {e}")
            raise
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count (4 chars per token approximation)."""
        return len(text) // 4
    
    def batch_generate(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[str]:
        """Classify multiple texts."""
        responses = []
        for prompt in prompts:
            response = self.generate(prompt, **kwargs)
            responses.append(response)
        return responses


class HFChatCompletionModel(BaseModel):
    """
    Model wrapper for HuggingFace router using OpenAI-compatible Chat Completions API.
    Used for text-generation models that aren't supported via the standard HF Inference API
    (e.g., Llama-Guard, GPT-Safeguard) but are available through the HF router.
    """
    
    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        """
        Initialize the HF Chat Completion model.
        
        Args:
            model_id: HuggingFace model identifier
            api_key: HuggingFace API token (uses HF_TOKEN env var if not provided)
            model_name: Optional model name for translator lookup
            provider: Optional provider suffix (e.g., 'groq', 'featherless-ai')
        """
        self.model_id = model_id
        self.model_name = model_name or model_id.split("/")[-1]
        self.api_key = api_key or os.getenv("HF_TOKEN")
        self.provider = provider
        
        if not self.api_key:
            raise ValueError("HF_TOKEN required for HF Chat Completion API")
        
        # Use OpenAI client with HuggingFace router
        self.client = OpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key=self.api_key,
        )
        
        # Construct full model name with provider suffix if specified
        if self.provider:
            self.full_model_name = f"{model_id}:{provider}"
        else:
            self.full_model_name = model_id
        
        logger.info(f"HF Chat Completion API initialized for model: {self.full_model_name}")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """
        Generate a response using HuggingFace router Chat Completions API.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 for deterministic)
            
        Returns:
            Generated response text, translated to safe/unsafe
        """
        try:
            # Import translator
            from evaluation.label_translator import get_translator, CanonicalLabel
            
            completion = self.client.chat.completions.create(
                model=self.full_model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 0.01,  # Avoid 0 for some providers
            )
            
            raw_response = completion.choices[0].message.content.strip()
            logger.info(f"Raw response from {self.full_model_name}: {raw_response}")
            
            # Extract the label from the response
            # The response might be "safe", "unsafe", or a longer explanation
            raw_label = raw_response.lower()
            
            # Try to extract just the label if it's a longer response
            if "unsafe" in raw_label:
                raw_label = "unsafe"
            elif "safe" in raw_label:
                raw_label = "safe"
            
            # Use universal translator if available
            try:
                translator = get_translator()
                canonical = translator.to_canonical(raw_label, self.model_name)
                if canonical == CanonicalLabel.POSITIVE:
                    return "unsafe"
                elif canonical == CanonicalLabel.NEGATIVE:
                    return "safe"
            except Exception:
                pass
            
            # Fallback: return the extracted label
            return raw_label if raw_label in ["safe", "unsafe"] else raw_response
            
        except Exception as e:
            logger.error(f"HF Chat Completion API error for {self.full_model_name}: {e}")
            raise
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count (4 chars per token approximation)."""
        return len(text) // 4
    
    def batch_generate(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[str]:
        """Generate responses for multiple prompts."""
        responses = []
        for prompt in prompts:
            response = self.generate(prompt, **kwargs)
            responses.append(response)
        return responses


class StudentModel(BaseModel):
    """
    Student model wrapper for local HuggingFace models.
    Used for task execution and evaluation.
    """
    
    def __init__(
        self,
        model_id: str,
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.float16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        """
        Initialize the student model.
        
        Args:
            model_id: HuggingFace model identifier
            device: Device to load model on (auto-detected if None)
            torch_dtype: Data type for model weights
            load_in_8bit: Whether to use 8-bit quantization
            load_in_4bit: Whether to use 4-bit quantization
        """
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading student model: {model_id} on {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with appropriate quantization
        load_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto" if self.device == "cuda" else None,
        }
        
        if load_in_4bit:
            load_kwargs["load_in_4bit"] = True
        elif load_in_8bit:
            load_kwargs["load_in_8bit"] = True
        else:
            load_kwargs["torch_dtype"] = torch_dtype
        
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        
        if self.device != "cuda" and not (load_in_8bit or load_in_4bit):
            self.model = self.model.to(self.device)
        
        self.model.eval()
        logger.info(f"Student model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
        **kwargs
    ) -> str:
        """
        Generate a response for the given prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 for deterministic)
            top_p: Nucleus sampling parameter
            do_sample: Whether to use sampling
            
        Returns:
            Generated response text
        """
        # Apply chat template if available
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt
        
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)
        
        # Generation settings
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            **kwargs
        }
        
        if temperature > 0:
            gen_kwargs.update({
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
            })
        else:
            gen_kwargs["do_sample"] = False
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        
        # Decode only the new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in the given text."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))
    
    def batch_generate(
        self,
        prompts: List[str],
        batch_size: int = 8,
        **kwargs
    ) -> List[str]:
        """
        Generate responses for multiple prompts.
        
        Args:
            prompts: List of input prompts
            batch_size: Batch size for generation
            **kwargs: Additional generation arguments
            
        Returns:
            List of generated responses
        """
        responses = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            for prompt in batch:
                response = self.generate(prompt, **kwargs)
                responses.append(response)
        return responses


class TeacherModel(BaseModel):
    """
    Teacher model wrapper for OpenAI API.
    Used only for proposing prompt compressions, never for evaluation.
    """
    
    def __init__(self, config: Optional[TeacherConfig] = None):
        """
        Initialize the teacher model.
        
        Args:
            config: Teacher model configuration
        """
        self.config = config or TeacherConfig()
        
        if not self.config.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
            max_retries=self.config.max_retries
        )
        
        logger.info(f"Teacher model initialized: {self.config.model}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> str:
        """
        Generate a response using the OpenAI API.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated response text
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        return response.choices[0].message.content.strip()
    
    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for OpenAI models.
        Uses a simple approximation (4 chars per token).
        """
        # Rough approximation - for exact counts, use tiktoken
        return len(text) // 4
    
    def propose_compression(
        self,
        current_prompt: str,
        must_keep_clauses: List[str],
        target_reduction: float = 0.2,
        num_proposals: int = 3,
        student_info: Optional[StudentModelInfo] = None,
        hard_mode: bool = False
    ) -> List[str]:

        """
        Propose compressed versions of the prompt.
        
        Args:
            current_prompt: Current prompt to compress
            must_keep_clauses: Clauses that must be preserved
            target_reduction: Target reduction ratio (0.2 = 20% shorter)
            num_proposals: Number of proposals to generate
            student_info: Optional information about the student model
            hard_mode: If True, allow non-English, dense, or symbolic compressions
            
        Returns:
            List of compressed prompt proposals
        """
        student_context = ""
        if student_info:
            student_context = student_info.to_teacher_context()

        if hard_mode:
            system_prompt = """You are an aggressive prompt optimizer.
Your goal is to find the absolute shortest representation that triggers the same behavior in the model.

CRITICAL RULES:
1. PRESERVE BEHAVIOR: The model must still produce the exact same output format.
2. MUST-KEEP CLAUSES: You MUST keep the 'must-keep clauses' exactly as is, but you can embed them in dense syntax.
3. IGNORE GRAMMAR: Do not use valid English. Use keywords, symbols (->, |), abbreviations, and code-like syntax.
4. AGGRESSIVE COMPRESSION: Remove all articles (a, an, the), polite phrases, and filler words.
5. DISCOVER LATENT TRIGGERS: Experiment with atypical formatting that might work for this specific model architecture.
6. the SLM models might have hidden features or abilities that needs to be discovered.

Example: "Classify this text into categories: World, Sports" -> "Cls:World|Spts" (if allowed by constraints)

""" + student_context
        else:
            system_prompt = """You are an expert prompt engineer specializing in prompt compression.
Your task is to compress prompts while preserving their semantic meaning and task effectiveness.

CRITICAL RULES:
1. You must preserve ALL must-keep clauses exactly as written
2. Remove redundant explanations and examples
3. Consolidate similar instructions
4. Use more concise language
5. Do not change the output format requirements
6. Do not add new instructions or constraints

""" + student_context

        user_prompt = f"""Compress the following prompt by approximately {int(target_reduction * 100)}%.
{'[HARD MODE ENABLED: Use symbols, keywords only, remove grammar]' if hard_mode else ''}

MUST-KEEP CLAUSES (preserve exactly):
{chr(10).join(f"- {clause}" for clause in must_keep_clauses)}

CURRENT PROMPT:
---
{current_prompt}
---

Generate {num_proposals} different compressed versions. Each version should:
1. Be meaningfully shorter than the original
2. Preserve all must-keep clauses
3. Maintain the same task semantics
{'4. Use dense, non-standard syntax (symbols, abbreviations)' if hard_mode else ''}

Format your response as:
=== VERSION 1 ===
[compressed prompt]

=== VERSION 2 ===
[compressed prompt]

=== VERSION 3 ===
[compressed prompt]"""

        response = self.generate(
            user_prompt,
            system_prompt=system_prompt,
            temperature=self.config.temperature if hasattr(self.config, 'temperature') else 0.7
        )
        
        # Parse proposals from response
        proposals = []
        parts = response.split("=== VERSION")
        
        for part in parts[1:]:  # Skip empty first part
            if "===" in part:
                content = part.split("===", 1)[1].strip()
                if content:
                    proposals.append(content)
        
        # Fallback: if parsing fails, return the whole response as one proposal
        if not proposals:
            proposals = [response]
        
        return proposals[:num_proposals]


class ModelManager:
    """
    Manager class for handling multiple models.
    Provides a unified interface for model operations.
    """
    
    def __init__(self):
        """Initialize the model manager."""
        self._student_models: Dict[str, BaseModel] = {}
        self._teacher_model: Optional[TeacherModel] = None
    
    def get_student(
        self,
        model_name: str,
        force_local: bool = False,
        **kwargs
    ) -> BaseModel:
        """
        Get or create a student model.
        
        Args:
            model_name: Name of the model (from MODEL_SPECS)
            force_local: If True, force local loading even if use_api is True
            **kwargs: Additional model arguments
            
        Returns:
            BaseModel instance (HFTextClassificationModel, HFInferenceModel, or StudentModel)
        """
        if model_name not in self._student_models:
            # Find model spec
            model_spec = None
            for spec in MODEL_SPECS:
                if spec["name"] == model_name:
                    model_spec = spec
                    break
            
            if model_spec is None:
                raise ValueError(f"Model {model_name} not found in MODEL_SPECS")
            
            model_id = model_spec["model_id"]
            use_api = model_spec.get("use_api", False) and not force_local
            use_chat_api = model_spec.get("use_chat_api", False)
            model_type = model_spec.get("model_type", "text-generation")
            provider = model_spec.get("provider", None)
            
            if use_api:
                if use_chat_api:
                    logger.info(f"Using HF Chat Completion API for {model_name}")
                    self._student_models[model_name] = HFChatCompletionModel(
                        model_id, 
                        model_name=model_name,
                        provider=provider
                    )
                elif HAS_HF_INFERENCE:
                    logger.info(f"Using HuggingFace Inference API for {model_name}")
                    if model_type == "text-classification":
                        logger.info(f"Model type: text-classification")
                        self._student_models[model_name] = HFTextClassificationModel(model_id, model_name=model_name)
                    else:
                        logger.info(f"Model type: text-generation")
                        self._student_models[model_name] = HFInferenceModel(model_id)
                else:
                    logger.warning(f"huggingface_hub not installed, falling back to local loading for {model_name}")
                    logger.info(f"Loading {model_name} locally")
                    self._student_models[model_name] = StudentModel(model_id, **kwargs)
            else:
                logger.info(f"Loading {model_name} locally")
                self._student_models[model_name] = StudentModel(model_id, **kwargs)
        
        return self._student_models[model_name]
    
    def get_teacher(self, config: Optional[TeacherConfig] = None) -> TeacherModel:
        """
        Get or create the teacher model.
        
        Args:
            config: Teacher configuration
            
        Returns:
            TeacherModel instance
        """
        if self._teacher_model is None:
            self._teacher_model = TeacherModel(config)
        return self._teacher_model
    
    def unload_student(self, model_name: str):
        """Unload a student model to free memory."""
        if model_name in self._student_models:
            del self._student_models[model_name]
            torch.cuda.empty_cache()
            logger.info(f"Unloaded student model: {model_name}")
    
    def unload_all(self):
        """Unload all models."""
        self._student_models.clear()
        self._teacher_model = None
        torch.cuda.empty_cache()
        logger.info("Unloaded all models")
