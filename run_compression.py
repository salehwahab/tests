#!/usr/bin/env python3
"""
PC-ITL: Prompt Compression via Teacher-Guided Iterative Optimization
Main entry point for running prompt compression experiments.
"""

import argparse
import sys
import os
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    PCITLConfig, OptimizationConfig, TeacherConfig, OutputConfig,
    MODEL_SPECS, TASK_CONFIGS, is_compatible, get_compatible_models,
    get_compatible_tasks
)
from models import ModelManager
from tasks import get_task, list_tasks, load_task_data
from optimization import PromptOptimizer
from utils import setup_logging, set_seed, ExperimentLogger
from visualization import ParetoPlotter


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="PC-ITL: Prompt Compression via Teacher-Guided Iterative Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run compression on classification task with TinyLlama
  python run_compression.py --task classification --model TinyLlama-1.1B
  
  # Run with custom tolerance and iterations
  python run_compression.py --task structured_extraction --model Qwen2.5-1.5B \\
      --tolerance 0.03 --max-iterations 30
  
  # Run all tasks on all models
  python run_compression.py --all-tasks --all-models --output-dir ./results
  
  # List available tasks and models
  python run_compression.py --list
"""
    )
    
    # Task and model selection
    parser.add_argument(
        "--task", "-t",
        type=str,
        choices=list(TASK_CONFIGS.keys()),
        default="classification",
        help="Task to run compression on"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="Gemma-2B",
        help="Student model to use (name from MODEL_SPECS)"
    )
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Run on all available tasks"
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run on all available models"
    )
    
    # Optimization parameters
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="Performance tolerance (accept if score >= baseline - tolerance)"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum optimization iterations"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop after N iterations without improvement"
    )
    parser.add_argument(
        "--target-compression",
        type=float,
        default=0.8,
        help="Target compression ratio (0.5 = 50%% reduction)"
    )
    parser.add_argument(
        "--num-proposals",
        type=int,
        default=5,
        help="Number of compression proposals per iteration"
    )
    
    # Data parameters
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Maximum validation samples per evaluation"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    # Teacher model
    parser.add_argument(
        "--teacher-model",
        type=str,
        default="gpt-4o",
        help="OpenAI model to use as teacher"
    )
    parser.add_argument(
        "--teacher-temperature",
        type=float,
        default=0.7,
        help="Temperature for teacher proposals"
    )
    parser.add_argument(
        "--hard-mode",
        action="store_true",
        help="Enable aggressive, non-standard compression (symbols, abbreviations)"
    )
    
    # Output options
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./outputs",
        help="Output directory for results"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Name for this experiment"
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        default=True,
        help="Save visualization plots"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable plot generation"
    )
    
    # Utility options
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available tasks and models"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Minimal output"
    )
    
    return parser.parse_args()


def list_available():
    """Print available tasks and models."""
    print("\n=== Available Tasks ===")
    for name, config in TASK_CONFIGS.items():
        print(f"  {name:25} - {config.name}")
        print(f"    {'':25}   Metric: {config.metric_type.value}")
        print(f"    {'':25}   Dataset: {config.dataset_name}")
    
    print("\n=== Available Models ===")
    for spec in MODEL_SPECS:
        print(f"  {spec['name']:25} - {spec['model_id']}")
    
    print()


def run_single_experiment(
    task_name: str,
    model_name: str,
    config: PCITLConfig,
    model_manager: ModelManager,
    experiment_logger: ExperimentLogger
):
    """Run a single task/model experiment."""
    import logging
    logger = logging.getLogger(__name__)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Task: {task_name} | Model: {model_name}")
    logger.info(f"{'='*60}")
    
    try:
        # Get task configuration
        task_config = get_task(task_name)
        
        # Load validation data
        logger.info("Loading validation data...")
        validation_data = load_task_data(
            task_name,
            split=task_config.dataset_split,
            max_samples=config.optimization.max_samples or task_config.max_samples
        )
        logger.info(f"Loaded {len(validation_data)} samples")
        
        # Load models
        logger.info(f"Loading student model: {model_name}...")
        student_model = model_manager.get_student(model_name)
        
        logger.info("Initializing teacher model...")
        teacher_model = model_manager.get_teacher(config.teacher)
        
        # Create optimizer
        optimizer = PromptOptimizer(
            student_model=student_model,
            teacher_model=teacher_model,
            task_config=task_config,
            optimization_config=config.optimization,
            validation_data=validation_data
        )
        
        # Run optimization
        logger.info("Starting optimization...")
        result = optimizer.optimize()
        
        # Log result
        experiment_logger.log_result(
            result=result,
            task_name=task_name,
            model_name=model_name,
            seed=config.optimization.seed,
            tolerance=config.optimization.tolerance
        )
        
        # Unload model to free memory
        model_manager.unload_student(model_name)
        
        return result
        
    except Exception as e:
        logger.error(f"Failed: {task_name}/{model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main entry point."""
    args = parse_args()
    
    # Handle list command
    if args.list:
        list_available()
        return 0
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "WARNING" if args.quiet else "INFO"
    setup_logging(level=log_level)
    
    import logging
    logger = logging.getLogger(__name__)
    
    # Set random seed
    set_seed(args.seed)
    
    # Build configuration
    config = PCITLConfig(
        optimization=OptimizationConfig(
            tolerance=args.tolerance,
            max_iterations=args.max_iterations,
            patience=args.patience,
            target_compression_ratio=args.target_compression,
            num_proposals_per_iteration=args.num_proposals,
            seed=args.seed,
            max_samples=args.max_samples,
            hard_mode=args.hard_mode
        ),
        teacher=TeacherConfig(
            model=args.teacher_model,
            temperature=args.teacher_temperature
        ),
        output=OutputConfig(
            output_dir=args.output_dir,
            experiment_name=args.experiment_name,
            save_plots=args.save_plots and not args.no_plots
        )
    )
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize experiment logger
    experiment_logger = ExperimentLogger(
        output_dir=str(output_dir),
        experiment_name=args.experiment_name
    )
    
    # Initialize model manager
    model_manager = ModelManager()
    
    # Determine tasks and models to run
    if args.all_tasks:
        tasks = list(TASK_CONFIGS.keys())
    else:
        tasks = [args.task]
    
    if args.all_models:
        models = [spec["name"] for spec in MODEL_SPECS]
    else:
        models = [args.model]
    
    logger.info(f"Running {len(tasks)} task(s) on {len(models)} model(s)")
    logger.info(f"Tasks: {tasks}")
    logger.info(f"Models: {models}")

    # Validate model-task compatibility
    logger.info("\nValidating model-task compatibility...")
    valid_pairs = []
    incompatible_pairs = []

    for task_name in tasks:
        for model_name in models:
            if is_compatible(model_name, task_name):
                valid_pairs.append((task_name, model_name))
                logger.debug(f"  ✓ {model_name} + {task_name}: Compatible")
            else:
                incompatible_pairs.append((task_name, model_name))
                compatible_models = get_compatible_models(task_name)
                logger.warning(
                    f"  ✗ {model_name} + {task_name}: INCOMPATIBLE\n"
                    f"    Compatible models for {task_name}: {', '.join(compatible_models) if compatible_models else 'None'}"
                )

    # Report validation results
    if incompatible_pairs:
        logger.warning(f"\n⚠️  Found {len(incompatible_pairs)} incompatible model-task pair(s)")
        logger.warning("These pairs will be skipped automatically.\n")

    if not valid_pairs:
        logger.error("❌ No valid model-task pairs to run!")
        logger.error("\nSuggestions:")
        for task_name in tasks:
            compatible_models = get_compatible_models(task_name)
            if compatible_models:
                logger.error(f"  - For task '{task_name}', use one of: {', '.join(compatible_models)}")
        for model_name in models:
            compatible_tasks = get_compatible_tasks(model_name)
            if compatible_tasks:
                logger.error(f"  - For model '{model_name}', use one of: {', '.join(compatible_tasks)}")
        return 1

    logger.info(f"✓ {len(valid_pairs)} valid model-task pair(s) will be executed\n")

    # Run experiments (only on valid pairs)
    all_results = {}

    for task_name in tasks:
        all_results[task_name] = {}
        for model_name in models:
            # Skip incompatible pairs
            if not is_compatible(model_name, task_name):
                logger.debug(f"Skipping incompatible pair: {model_name} + {task_name}")
                continue
            result = run_single_experiment(
                task_name=task_name,
                model_name=model_name,
                config=config,
                model_manager=model_manager,
                experiment_logger=experiment_logger
            )
            if result:
                all_results[task_name][model_name] = result
    
    # Generate plots
    if config.output.save_plots and all_results:
        logger.info("Generating plots...")
        plotter = ParetoPlotter(output_dir=str(output_dir / "plots"))
        
        try:
            plotter.create_summary_dashboard(all_results)
            plotter.plot_all_tasks(all_results)
        except Exception as e:
            logger.warning(f"Failed to generate plots: {e}")
    
    # Save summary
    experiment_logger.save_summary()
    report = experiment_logger.create_report()
    
    # Print summary
    stats = experiment_logger.get_summary_stats()
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    print(f"Experiments run: {stats.get('num_experiments', 0)}")
    print(f"Average compression: {stats.get('avg_compression_ratio', 0):.1%}")
    print(f"Average score delta: {stats.get('avg_score_delta', 0):+.4f}")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
