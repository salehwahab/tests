"""
Visualization for PC-ITL
Pareto frontier plots and model comparison charts.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


logger = logging.getLogger(__name__)


# Color palette for different models
MODEL_COLORS = {
    "Qwen2.5-7B": "#1f77b4",
    "Llama-3.1-8B": "#ff7f0e",
    "TinyLlama-1.1B": "#2ca02c",
    "Gemma-2B": "#d62728",
    "Qwen2.5-1.5B": "#9467bd",
    "Mistral-7B": "#8c564b",
    "OLMo-7B": "#e377c2",
    "DeepSeek-R1-1.5B": "#7f7f7f",
    "Llama-3.2-1B": "#bcbd22",
}


def _check_matplotlib():
    """Check if matplotlib is available."""
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting. Install with: pip install matplotlib")


def plot_pareto_frontier(
    pareto_points: List[Tuple[int, float]],
    title: str = "Pareto Frontier: Tokens vs. Performance",
    xlabel: str = "Token Count",
    ylabel: str = "Score",
    baseline_point: Optional[Tuple[int, float]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> Optional[Any]:
    """
    Plot the Pareto frontier of compression vs. performance.
    
    Args:
        pareto_points: List of (tokens, score) tuples
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        baseline_point: Optional baseline point to highlight
        save_path: Path to save the figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure or None
    """
    _check_matplotlib()
    
    if not pareto_points:
        logger.warning("No Pareto points to plot")
        return None
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort points by token count
    points = sorted(pareto_points, key=lambda x: x[0])
    tokens = [p[0] for p in points]
    scores = [p[1] for p in points]
    
    # Plot the frontier line
    ax.plot(tokens, scores, 'b-', linewidth=2, label='Pareto Frontier', alpha=0.7)
    
    # Plot individual points
    ax.scatter(tokens, scores, c='blue', s=80, zorder=5)
    
    # Highlight baseline if provided
    if baseline_point:
        ax.scatter([baseline_point[0]], [baseline_point[1]], 
                   c='red', s=150, marker='*', zorder=10, label='Baseline')
    
    # Fill the dominated region
    if len(tokens) > 1:
        ax.fill_between(tokens, scores, min(scores) - 0.1, alpha=0.1, color='blue')
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Invert x-axis so fewer tokens is to the right (better)
    ax.invert_xaxis()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved Pareto plot: {save_path}")
    
    return fig


def plot_compression_comparison(
    results: Dict[str, Dict[str, Any]],
    metric: str = "compression_ratio",
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> Optional[Any]:
    """
    Plot comparison of compression results across models.
    
    Args:
        results: Dict mapping model names to result dictionaries
        metric: Metric to plot (compression_ratio, final_score, etc.)
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure or None
    """
    _check_matplotlib()
    
    if not results:
        logger.warning("No results to plot")
        return None
    
    fig, ax = plt.subplots(figsize=figsize)
    
    models = list(results.keys())
    values = [results[m].get(metric, 0) for m in models]
    colors = [MODEL_COLORS.get(m, '#333333') for m in models]
    
    bars = ax.bar(models, values, color=colors, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        label = f'{val:.1%}' if metric == 'compression_ratio' else f'{val:.3f}'
        ax.annotate(label,
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    if title is None:
        title = f"Comparison: {metric.replace('_', ' ').title()}"
    
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved comparison plot: {save_path}")
    
    return fig


def plot_model_comparison(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> Optional[Any]:
    """
    Create a comprehensive comparison of all models.
    
    Args:
        results: Dict mapping model names to OptimizationResult or result dict
        save_path: Path to save the figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure or None
    """
    _check_matplotlib()
    
    if not results:
        logger.warning("No results to plot")
        return None
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    models = list(results.keys())
    
    # Extract metrics
    def get_metric(result, key):
        if hasattr(result, key):
            return getattr(result, key)
        elif isinstance(result, dict):
            return result.get(key, 0)
        return 0
    
    compression_ratios = [get_metric(results[m], 'compression_ratio') for m in models]
    final_scores = [get_metric(results[m], 'final_score') for m in models]
    original_scores = [get_metric(results[m], 'original_score') for m in models]
    iterations = [get_metric(results[m], 'iterations') for m in models]
    
    colors = [MODEL_COLORS.get(m, '#333333') for m in models]
    
    # Plot 1: Compression Ratio
    ax1 = axes[0, 0]
    ax1.barh(models, compression_ratios, color=colors, edgecolor='black')
    ax1.set_xlabel("Compression Ratio")
    ax1.set_title("Compression Achieved", fontweight='bold')
    ax1.set_xlim(0, 1)
    for i, v in enumerate(compression_ratios):
        ax1.text(v + 0.02, i, f'{v:.1%}', va='center')
    
    # Plot 2: Score Comparison
    ax2 = axes[0, 1]
    x = range(len(models))
    width = 0.35
    ax2.bar([i - width/2 for i in x], original_scores, width, label='Original', color='lightgray', edgecolor='black')
    ax2.bar([i + width/2 for i in x], final_scores, width, label='Optimized', color=colors, edgecolor='black')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.set_ylabel("Score")
    ax2.set_title("Score: Original vs Optimized", fontweight='bold')
    ax2.legend()
    
    # Plot 3: Score Delta
    ax3 = axes[1, 0]
    score_deltas = [f - o for f, o in zip(final_scores, original_scores)]
    bar_colors = ['green' if d >= 0 else 'red' for d in score_deltas]
    ax3.barh(models, score_deltas, color=bar_colors, edgecolor='black')
    ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_xlabel("Score Delta")
    ax3.set_title("Performance Change", fontweight='bold')
    for i, v in enumerate(score_deltas):
        ax3.text(v + 0.005 if v >= 0 else v - 0.02, i, f'{v:+.3f}', va='center')
    
    # Plot 4: Iterations
    ax4 = axes[1, 1]
    ax4.barh(models, iterations, color=colors, edgecolor='black')
    ax4.set_xlabel("Iterations")
    ax4.set_title("Convergence Speed", fontweight='bold')
    for i, v in enumerate(iterations):
        ax4.text(v + 0.2, i, str(v), va='center')
    
    plt.suptitle("Multi-Model Prompt Compression Comparison", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved model comparison plot: {save_path}")
    
    return fig


class ParetoPlotter:
    """
    Class for creating and managing Pareto frontier visualizations.
    """
    
    def __init__(self, output_dir: str):
        """
        Initialize the plotter.
        
        Args:
            output_dir: Directory to save plots
        """
        _check_matplotlib()
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if HAS_SEABORN:
            sns.set_style("whitegrid")
            sns.set_palette("husl")
    
    def plot_task_results(
        self,
        task_name: str,
        model_results: Dict[str, List[Tuple[int, float]]]
    ) -> str:
        """
        Plot Pareto frontiers for multiple models on a single task.
        
        Args:
            task_name: Name of the task
            model_results: Dict mapping model names to Pareto points
            
        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for model_name, points in model_results.items():
            if not points:
                continue
            
            points = sorted(points, key=lambda x: x[0])
            tokens = [p[0] for p in points]
            scores = [p[1] for p in points]
            
            color = MODEL_COLORS.get(model_name, None)
            ax.plot(tokens, scores, 'o-', label=model_name, color=color, 
                    linewidth=2, markersize=8)
        
        ax.set_xlabel("Token Count", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title(f"Pareto Frontiers: {task_name}", fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
        
        plt.tight_layout()
        
        save_path = self.output_dir / f"pareto_{task_name.replace(' ', '_').lower()}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_all_tasks(
        self,
        all_results: Dict[str, Dict[str, Any]]
    ) -> List[str]:
        """
        Plot results for all tasks.
        
        Args:
            all_results: Nested dict of task -> model -> result
            
        Returns:
            List of saved figure paths
        """
        paths = []
        
        for task_name, model_results in all_results.items():
            # Extract Pareto points from results
            pareto_data = {}
            for model_name, result in model_results.items():
                if hasattr(result, 'pareto_frontier'):
                    pareto_data[model_name] = result.pareto_frontier
                elif isinstance(result, dict) and 'pareto_frontier' in result:
                    pareto_data[model_name] = result['pareto_frontier']
            
            if pareto_data:
                path = self.plot_task_results(task_name, pareto_data)
                paths.append(path)
        
        return paths
    
    def create_summary_dashboard(
        self,
        all_results: Dict[str, Dict[str, Any]],
        filename: str = "summary_dashboard.png"
    ) -> str:
        """
        Create a summary dashboard with all tasks.
        
        Args:
            all_results: Nested dict of task -> model -> result
            filename: Output filename
            
        Returns:
            Path to saved figure
        """
        n_tasks = len(all_results)
        if n_tasks == 0:
            return ""
        
        cols = min(3, n_tasks)
        rows = (n_tasks + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
        
        for idx, (task_name, model_results) in enumerate(all_results.items()):
            row, col = divmod(idx, cols)
            ax = axes[row][col]
            
            for model_name, result in model_results.items():
                if hasattr(result, 'pareto_frontier'):
                    points = result.pareto_frontier
                elif isinstance(result, dict) and 'pareto_frontier' in result:
                    points = result['pareto_frontier']
                else:
                    continue
                
                if not points:
                    continue
                
                points = sorted(points, key=lambda x: x[0])
                tokens = [p[0] for p in points]
                scores = [p[1] for p in points]
                
                color = MODEL_COLORS.get(model_name, None)
                ax.plot(tokens, scores, 'o-', label=model_name, color=color, 
                        linewidth=1.5, markersize=5)
            
            ax.set_title(task_name, fontweight='bold')
            ax.set_xlabel("Tokens")
            ax.set_ylabel("Score")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.invert_xaxis()
        
        # Hide empty subplots
        for idx in range(n_tasks, rows * cols):
            row, col = divmod(idx, cols)
            axes[row][col].set_visible(False)
        
        plt.suptitle("PC-ITL Compression Results Dashboard", fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
