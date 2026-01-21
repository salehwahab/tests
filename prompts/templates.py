"""
Prompt Templates for PC-ITL
Structured prompt management with sections and formatting.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum
import re


class PromptSection(Enum):
    """Standard prompt sections."""
    ROLE = "role"
    TASK_DEFINITION = "task_definition"
    OUTPUT_FORMAT = "output_format"
    CONSTRAINTS = "constraints"
    EXAMPLES = "examples"
    INPUT = "input"


@dataclass
class SectionContent:
    """Content for a prompt section."""
    section: PromptSection
    content: str
    required: bool = True
    order: int = 0


@dataclass
class PromptTemplate:
    """
    Structured prompt template with defined sections.
    Supports rendering with input substitution and validation.
    """
    
    name: str
    sections: Dict[PromptSection, SectionContent] = field(default_factory=dict)
    section_separator: str = "\n\n"
    input_placeholder: str = "{input}"
    schema_placeholder: str = "{schema}"
    
    def __post_init__(self):
        """Initialize section order if not set."""
        default_order = {
            PromptSection.ROLE: 0,
            PromptSection.TASK_DEFINITION: 1,
            PromptSection.OUTPUT_FORMAT: 2,
            PromptSection.CONSTRAINTS: 3,
            PromptSection.EXAMPLES: 4,
            PromptSection.INPUT: 5,
        }
        for section, content in self.sections.items():
            if content.order == 0:
                content.order = default_order.get(section, 99)
    
    @classmethod
    def from_text(
        cls,
        name: str,
        text: str,
        section_markers: Optional[Dict[str, PromptSection]] = None
    ) -> "PromptTemplate":
        """
        Parse a prompt template from plain text.
        
        Args:
            name: Template name
            text: Raw prompt text
            section_markers: Mapping of text markers to sections
            
        Returns:
            PromptTemplate instance
        """
        if section_markers is None:
            section_markers = {
                "TASK DEFINITION": PromptSection.TASK_DEFINITION,
                "OUTPUT FORMAT": PromptSection.OUTPUT_FORMAT,
                "CONSTRAINTS": PromptSection.CONSTRAINTS,
                "EXAMPLES": PromptSection.EXAMPLES,
                "FORBIDDEN": PromptSection.CONSTRAINTS,
            }
        
        template = cls(name=name)
        
        # Try to parse sections from the text
        lines = text.split("\n")
        current_section = PromptSection.ROLE
        current_content = []
        
        for line in lines:
            # Check if this line is a section header
            is_header = False
            for marker, section in section_markers.items():
                if marker in line.upper() and ":" in line:
                    # Save previous section
                    if current_content:
                        content_text = "\n".join(current_content).strip()
                        if content_text:
                            template.sections[current_section] = SectionContent(
                                section=current_section,
                                content=content_text
                            )
                    current_section = section
                    current_content = []
                    is_header = True
                    break
            
            if not is_header:
                current_content.append(line)
        
        # Save the last section
        if current_content:
            content_text = "\n".join(current_content).strip()
            if content_text:
                template.sections[current_section] = SectionContent(
                    section=current_section,
                    content=content_text
                )
        
        # If no sections were found, treat the whole text as task definition
        if not template.sections:
            template.sections[PromptSection.TASK_DEFINITION] = SectionContent(
                section=PromptSection.TASK_DEFINITION,
                content=text.strip()
            )
        
        return template
    
    def render(
        self,
        input_text: str,
        schema: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Render the prompt with input substitution.
        
        Args:
            input_text: Input to substitute into the template
            schema: Optional schema to substitute
            **kwargs: Additional substitutions
            
        Returns:
            Rendered prompt string
        """
        # Sort sections by order
        sorted_sections = sorted(
            self.sections.values(),
            key=lambda s: s.order
        )
        
        # Combine sections
        parts = []
        for section_content in sorted_sections:
            content = section_content.content
            parts.append(content)
        
        prompt = self.section_separator.join(parts)
        
        # Substitute placeholders
        prompt = prompt.replace(self.input_placeholder, input_text)
        if schema is not None:
            prompt = prompt.replace(self.schema_placeholder, schema)
        
        for key, value in kwargs.items():
            prompt = prompt.replace(f"{{{key}}}", str(value))
        
        return prompt
    
    def to_text(self) -> str:
        """Convert template to plain text."""
        return self.render(self.input_placeholder, self.schema_placeholder)
    
    def update_section(self, section: PromptSection, content: str):
        """Update a section's content."""
        if section in self.sections:
            self.sections[section].content = content
        else:
            self.sections[section] = SectionContent(section=section, content=content)
    
    def get_section(self, section: PromptSection) -> Optional[str]:
        """Get a section's content."""
        if section in self.sections:
            return self.sections[section].content
        return None
    
    def extract_must_keep(self, must_keep_clauses: List[str]) -> Dict[str, List[str]]:
        """
        Find which sections contain each must-keep clause.
        
        Args:
            must_keep_clauses: List of clauses to find
            
        Returns:
            Mapping of clause to list of sections containing it
        """
        result = {}
        prompt_text = self.to_text()
        
        for clause in must_keep_clauses:
            result[clause] = []
            for section, content in self.sections.items():
                if clause.lower() in content.content.lower():
                    result[clause].append(section.value)
        
        return result


@dataclass 
class PromptCandidate:
    """
    A candidate prompt being evaluated in the optimization loop.
    """
    text: str
    source: str  # "baseline", "teacher_proposal", "accepted"
    iteration: int = 0
    token_count: Optional[int] = None
    score: Optional[float] = None
    compression_ratio: Optional[float] = None
    
    def __post_init__(self):
        """Calculate compression ratio if baseline is available."""
        pass
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "text": self.text,
            "source": self.source,
            "iteration": self.iteration,
            "token_count": self.token_count,
            "score": self.score,
            "compression_ratio": self.compression_ratio,
        }


def create_template_from_config(baseline_prompt: str, task_name: str) -> PromptTemplate:
    """
    Create a PromptTemplate from a baseline prompt string.
    
    Args:
        baseline_prompt: The full baseline prompt text
        task_name: Name for the template
        
    Returns:
        PromptTemplate instance
    """
    return PromptTemplate.from_text(task_name, baseline_prompt)
