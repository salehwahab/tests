"""
Logging utilities for PC-ITL
Structured logging and CSV output for experiments.
"""

import os
import csv
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file to write logs to
        format_string: Custom format string
        
    Returns:
        Root logger instance
    """
    if format_string is None:
        format_string = "[%(asctime)s] %(levelname)s [%(name)s] %(message)s"
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    logger = logging.getLogger()
    
    # Add file handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(format_string))
        logger.addHandler(file_handler)
    
    return logger


@dataclass
class ExperimentRecord:
    """A single experiment record."""
    timestamp: str
    task_name: str
    model_name: str
    original_tokens: int
    final_tokens: int
    compression_ratio: float
    original_score: float
    final_score: float
    score_delta: float
    iterations: int
    total_proposals: int
    total_accepted: int
    acceptance_rate: float
    duration_seconds: float
    
    # Optional fields
    seed: Optional[int] = None
    tolerance: Optional[float] = None
    notes: Optional[str] = None


class ExperimentLogger:
    """
    Logger for experiment results with CSV and JSON output.
    """
    
    def __init__(
        self,
        output_dir: str,
        experiment_name: Optional[str] = None,
        save_prompts: bool = True
    ):
        """
        Initialize the experiment logger.
        
        Args:
            output_dir: Directory for output files
            experiment_name: Name of the experiment
            save_prompts: Whether to save prompt texts
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if experiment_name is None:
            experiment_name = datetime.now().strftime("exp_%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name
        
        self.save_prompts = save_prompts
        self.records: List[ExperimentRecord] = []
        
        # Create subdirectories
        self.prompts_dir = self.output_dir / "prompts"
        if save_prompts:
            self.prompts_dir.mkdir(exist_ok=True)
        
        # Initialize CSV file
        self.csv_path = self.output_dir / f"{experiment_name}_results.csv"
        self._init_csv()
        
        logging.info(f"Experiment logger initialized: {self.output_dir}")
    
    def _init_csv(self):
        """Initialize CSV file with headers."""
        if not self.csv_path.exists():
            headers = [
                "timestamp", "task_name", "model_name",
                "original_tokens", "final_tokens", "compression_ratio",
                "original_score", "final_score", "score_delta",
                "iterations", "total_proposals", "total_accepted", "acceptance_rate",
                "duration_seconds", "seed", "tolerance", "notes"
            ]
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
    
    def log_result(
        self,
        result,  # OptimizationResult
        task_name: str,
        model_name: str,
        seed: Optional[int] = None,
        tolerance: Optional[float] = None,
        notes: Optional[str] = None
    ):
        """
        Log an optimization result.
        
        Args:
            result: OptimizationResult from optimizer
            task_name: Name of the task
            model_name: Name of the model
            seed: Random seed used
            tolerance: Tolerance value used
            notes: Optional notes
        """
        record = ExperimentRecord(
            timestamp=datetime.now().isoformat(),
            task_name=task_name,
            model_name=model_name,
            original_tokens=result.original_tokens,
            final_tokens=result.final_tokens,
            compression_ratio=result.compression_ratio,
            original_score=result.original_score,
            final_score=result.final_score,
            score_delta=result.final_score - result.original_score,
            iterations=result.iterations,
            total_proposals=result.total_proposals,
            total_accepted=result.total_accepted,
            acceptance_rate=result.state.acceptance_rate,
            duration_seconds=result.duration_seconds,
            seed=seed,
            tolerance=tolerance,
            notes=notes
        )
        
        self.records.append(record)
        self._write_csv_row(record)
        
        # Save prompts
        if self.save_prompts:
            self._save_prompts(result, task_name, model_name)
        
        logging.info(f"Logged result for {task_name}/{model_name}")
    
    def _write_csv_row(self, record: ExperimentRecord):
        """Write a record to CSV."""
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                record.timestamp, record.task_name, record.model_name,
                record.original_tokens, record.final_tokens, f"{record.compression_ratio:.4f}",
                f"{record.original_score:.4f}", f"{record.final_score:.4f}", f"{record.score_delta:.4f}",
                record.iterations, record.total_proposals, record.total_accepted, f"{record.acceptance_rate:.4f}",
                f"{record.duration_seconds:.1f}", record.seed, record.tolerance, record.notes
            ])
    
    def _save_prompts(self, result, task_name: str, model_name: str):
        """Save original and optimized prompts."""
        safe_name = f"{task_name}_{model_name}".replace("/", "_").replace(" ", "_")
        
        # Original prompt
        with open(self.prompts_dir / f"{safe_name}_original.txt", 'w') as f:
            f.write(result.original_prompt)
        
        # Optimized prompt
        with open(self.prompts_dir / f"{safe_name}_optimized.txt", 'w') as f:
            f.write(result.optimized_prompt)
        
        # Pareto frontier
        with open(self.prompts_dir / f"{safe_name}_pareto.json", 'w') as f:
            json.dump(result.pareto_frontier, f, indent=2)
    
    def save_summary(self):
        """Save experiment summary as JSON."""
        summary = {
            "experiment_name": self.experiment_name,
            "num_records": len(self.records),
            "output_dir": str(self.output_dir),
            "csv_path": str(self.csv_path),
            "records": [asdict(r) for r in self.records]
        }
        
        summary_path = self.output_dir / f"{self.experiment_name}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logging.info(f"Saved experiment summary: {summary_path}")
        return summary_path
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics across all records."""
        if not self.records:
            return {}
        
        return {
            "num_experiments": len(self.records),
            "avg_compression_ratio": sum(r.compression_ratio for r in self.records) / len(self.records),
            "avg_score_delta": sum(r.score_delta for r in self.records) / len(self.records),
            "avg_acceptance_rate": sum(r.acceptance_rate for r in self.records) / len(self.records),
            "total_duration_seconds": sum(r.duration_seconds for r in self.records),
            "tasks": list(set(r.task_name for r in self.records)),
            "models": list(set(r.model_name for r in self.records))
        }
    
    def create_report(self) -> str:
        """Create a text report of the experiment."""
        stats = self.get_summary_stats()
        
        lines = [
            f"# Experiment Report: {self.experiment_name}",
            "",
            f"## Summary",
            f"- Total experiments: {stats.get('num_experiments', 0)}",
            f"- Average compression: {stats.get('avg_compression_ratio', 0):.1%}",
            f"- Average score delta: {stats.get('avg_score_delta', 0):+.4f}",
            f"- Average acceptance rate: {stats.get('avg_acceptance_rate', 0):.1%}",
            f"- Total duration: {stats.get('total_duration_seconds', 0):.0f}s",
            "",
            f"## Tasks: {', '.join(stats.get('tasks', []))}",
            f"## Models: {', '.join(stats.get('models', []))}",
            "",
            "## Detailed Results",
            ""
        ]
        
        for record in self.records:
            lines.extend([
                f"### {record.task_name} / {record.model_name}",
                f"- Compression: {record.original_tokens} → {record.final_tokens} tokens ({record.compression_ratio:.1%})",
                f"- Score: {record.original_score:.4f} → {record.final_score:.4f} ({record.score_delta:+.4f})",
                f"- Iterations: {record.iterations}, Accepted: {record.total_accepted}/{record.total_proposals}",
                ""
            ])
        
        report = "\n".join(lines)
        
        # Save report
        report_path = self.output_dir / f"{self.experiment_name}_report.md"
        with open(report_path, 'w') as f:
            f.write(report)
        
        return report
