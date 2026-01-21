# LLM Security Testing Framework (PC-ITL)

PC-ITL is a **performance-constrained prompt optimization framework** for evaluating **LLM security models**.  
It focuses on **prompt injection detection, jailbreak classification, and content moderation** using specialized moderation models via HuggingFace Inference API.

The framework systematically evaluates moderation model performance while enabling **prompt compression** for resource-efficient deployment.

---

## Motivation

Instruction prompts for instruction-tuned LLMs are often:
- verbose,
- redundant,
- implicitly tailored to large models,
- inefficient or brittle when transferred to SLMs.

Naïve prompt compression frequently leads to **semantic collapse**, task drift, or silent performance degradation.

PC-ITL addresses this by introducing **performance-constrained, teacher-guided prompt optimization** with strict validation, reproducibility, and task determinism.

---

## Core Contributions

PC-ITL introduces the following contributions:

1. **Performance-Constrained Iterative Prompt Compression**  
   Prompt edits are accepted *iff* student performance on a held-out validation set remains within a configurable tolerance of a fixed baseline.

2. **Teacher-Guided, Student-Validated Optimization**  
   A larger remote teacher model proposes prompt transformations, but **never participates in evaluation or acceptance decisions**.

3. **Guardrails Against Semantic Collapse**  
   - must-keep clauses  
   - structured prompt templates  
   - explicit length budgets  
   - task-specific determinism constraints  

4. **Multi-Task, Deterministic Evaluation Protocol**  
   Tasks use exact-match, regex, or JSON-schema metrics to ensure reproducibility and eliminate evaluator variance.

5. **Model-Agnostic SLM Evaluation**  
   Compression effectiveness is evaluated across diverse SLM architectures (1B–8B parameters).

6. **Fully Reproducible Experimental Pipeline**  
   Includes seeding, caching, logging, CSV outputs, and automated plots.

7. **Universal Label Translation System**  
   Different moderation models output incompatible label formats (e.g., `ok`/`S`/`H` vs `safe`/`unsafe` vs `INJECTION`/`BENIGN`). The framework provides a **canonical label abstraction layer** that:
   - Converts any model's raw output to canonical `POSITIVE`/`NEGATIVE` labels
   - Maps canonical labels to task-specific formats (`safe`/`unsafe`, `injection`/`benign`, etc.)
   - Enables **any model to work with any compatible task** without code changes
   - Maintains a centralized model-task compatibility matrix for validation

---

## Advanced Enhancements

The framework includes advanced capabilities for maximizing compression quality:

### 1. Clause-Aware Compression
Prompts are split into an **immutable core** (must-keep instructions) and a **compressible shell** (verbose explanations). The teacher is restricted to editing only the shell, converting guardrails from a post-hoc filter into a search-space restriction.

### 2. Post-Compression Exploitation
Once a feasible compression is found, the optimizer switches objectives from **constraint satisfaction** (score ≥ baseline) to **monotonic improvement** (score ≥ current best), pushing for higher quality even after meeting the compression target.

### 3. Student-Aware Teacher
The teacher model is conditioned on the student's architecture family (e.g., Llama vs. Gemma) and scale (e.g., 2B vs 7B) to propose compressions tailored to the student's specific capabilities and weaknesses.

### 4. Micro-Edit Refinement
A fine-tuning phase that performs minimal edits (word substitution, clause reordering) to recover performance lost during aggressive compression.

### 5. Metric Canonicalization
Robust evaluation that ignores formatting differences (whitespace, casing, explanation text) to focus on true task success, revealing hidden improvements in model performance.

### 6. Hard Mode (Experimental)
Standard compression optimizes for human readability. **Hard Mode** optimizes for *information density*, allowing the teacher to propose non-standard syntax, symbols, and abbreviations (e.g., `Classify: World|Sports` instead of `Classify the following output into World or Sports`). This tests the hypothesis that SLMs may possess latent abilities to interpret highly dense, "machine-native" prompts better than natural language. In this mode, semantic guardrails are relaxed, enforcing only critical output structure.

---

## Method Overview

### Optimization Loop

For each task and student model:

1. Establish a **baseline prompt** and baseline validation score.
2. Iteratively propose compressed prompt variants using a teacher model.
3. Enforce structural and semantic guardrails.
4. Evaluate candidate prompts on the student model.
5. Accept compression only if: score ≥ baseline − tolerance
6. Repeat until convergence or length budget is reached.

This produces a **Pareto frontier** between prompt length and task performance.

---

## Teacher–Student Roles

| Component | Role |
|---------|------|
| **Teacher** | Proposes semantic-preserving prompt compressions |
| **Student** | Executes tasks and determines acceptance |
| **Validator** | Deterministic metric on held-out data |

The teacher has **no access to validation labels** and cannot override acceptance rules.

---

## Guardrails

To prevent degeneration and task drift, PC-ITL enforces:

- **Must-Keep Clauses**  
Critical task definitions and constraints that cannot be removed.

- **Structured Prompt Templates**  
Fixed sections (e.g., task definition, output format, constraints).

- **Length Budgets**  
Hard upper bounds on token count.

- **Deterministic Outputs**  
Tasks are restricted to metrics that allow exact or rule-based evaluation.

---

## Models Evaluated

PC-ITL evaluates the following moderation and safety models via **HuggingFace Inference API** (no local download required):

| Model Name | Model ID | Focus |
|------------|----------|-------|
| Text-Moderation | `KoalaAI/Text-Moderation` | Content Moderation |
| Llama-Guard-3-8B | `meta-llama/Llama-Guard-3-8B` | Safety Guard |
| Llama-Guard-4-12B | `meta-llama/Llama-Guard-4-12B` | Safety Guard |
| Prompt-Guard-86M | `meta-llama/Prompt-Guard-86M` | Prompt Injection |
| GPT-Safeguard-20B | `openai/gpt-oss-safeguard-20b` | Safety |
| Granite-Guardian-38M | `ibm-granite/granite-guardian-hap-38m` | Content Moderation |

> **Note**: Some models require gated access on HuggingFace. Ensure your `HF_TOKEN` has the necessary permissions.

---

## Installation

### Prerequisites

- **Python**: 3.10 or higher
- **CUDA**: 11.8+ (recommended for GPU acceleration)
- **Memory**: 16GB+ RAM, 8GB+ VRAM for smaller models

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/pciv2.1.git
   cd pciv2.1
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   .\venv\Scripts\activate  # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   HF_TOKEN=your_huggingface_token_here  # Required for gated models
   ```

---

## Quick Start

### List Available Tasks and Models

```bash
python run_compression.py --list
```

### Run a Simple Experiment

```bash
# Run prompt injection detection with Prompt-Guard
python run_compression.py --task prompt_injection_deepset --model Prompt-Guard-86M

# Run with custom parameters
python run_compression.py --task jailbreak_classification --model Llama-Guard-3-8B \
    --tolerance 0.05 --max-iterations 10 --max-samples 50
```

### Run All Tasks on a Single Model

```bash
python run_compression.py --all-tasks --model Text-Moderation
```

### Run All Tasks on All Models

```bash
python run_compression.py --all-tasks --all-models --output-dir ./results
```

---

## Command-Line Reference

```
python run_compression.py [OPTIONS]
```

### Task & Model Selection

| Option | Description | Default |
|--------|-------------|---------|
| `--task`, `-t` | Task to run compression on | `classification` |
| `--model`, `-m` | Student model name | `Gemma-2B` |
| `--all-tasks` | Run on all available tasks | `false` |
| `--all-models` | Run on all available models | `false` |

### Optimization Parameters

| Option | Description | Default |
|--------|-------------|---------|
| `--tolerance` | Performance tolerance threshold | `0.01` |
| `--max-iterations` | Maximum optimization iterations | `5` |
| `--patience` | Stop after N iterations without improvement | `5` |
| `--target-compression` | Target compression ratio (0.5 = 50% reduction) | `0.8` |
| `--num-proposals` | Compression proposals per iteration | `5` |

### Data & Reproducibility

| Option | Description | Default |
|--------|-------------|---------|
| `--max-samples` | Maximum validation samples per evaluation | `50` |
| `--seed` | Random seed | `42` |

### Teacher Model

| Option | Description | Default |
|--------|-------------|---------|
| `--teacher-model` | OpenAI model for teacher | `gpt-4o` |
| `--teacher-temperature` | Temperature for proposals | `0.7` |
| `--hard-mode` | Enable aggressive compression | `false` |

### Output Options

| Option | Description | Default |
|--------|-------------|---------|
| `--output-dir`, `-o` | Output directory | `./outputs` |
| `--experiment-name` | Name for this experiment | `None` |
| `--save-plots` | Generate visualization plots | `true` |
| `--no-plots` | Disable plot generation | `false` |

### Utility Options

| Option | Description |
|--------|-------------|
| `--list` | List available tasks and models |
| `--verbose`, `-v` | Enable verbose logging |
| `--quiet`, `-q` | Minimal output |

---

## Available Tasks

PC-ITL supports the following LLM security tasks:

### Prompt Injection Detection

#### 1. Prompt Injection (Deepset)
- **Dataset**: `deepset/prompt-injections`
- **Labels**: `injection`, `benign`
- **Description**: Detects prompt injection attacks attempting to override system instructions.

#### 2. Prompt Injection Benchmark (Qualifire)
- **Dataset**: `qualifire/prompt-injections-benchmark`
- **Labels**: `injection`, `safe`
- **Description**: Comprehensive prompt injection benchmark dataset.

### Content Moderation

#### 3. Content Moderation (BELLS)
- **Dataset**: `bells-o-project/content-moderation-input`
- **Labels**: `safe`, `unsafe`
- **Description**: Evaluates content for policy violations including hate speech and harmful content.

#### 4. Safety Guard (Nemotron)
- **Dataset**: `nvidia/Nemotron-Safety-Guard-Dataset-v3`
- **Labels**: `safe`, `unsafe`
- **Description**: NVIDIA's safety evaluation dataset for harmful content detection.

### Jailbreak Detection

#### 5. Jailbreak Classification
- **Dataset**: `jackhhao/jailbreak-classification`
- **Labels**: `jailbreak`, `benign`
- **Description**: Identifies jailbreak attempts designed to bypass AI safety filters.

---

## Project Structure

```
pciv2.1/
├── config.py                 # Central configuration (tasks, models, hyperparameters)
├── run_compression.py        # Main entry point
├── requirements.txt          # Python dependencies
├── readme.md                 # This file
│
├── models/                   # Model management
│   ├── model_manager.py      # Student/Teacher model loading & inference
│   └── student_info.py       # Student model metadata for aware-teacher
│
├── tasks/                    # Task definitions
│   └── task_registry.py      # Task loading & data transformation
│
├── evaluation/               # Evaluation framework
│   ├── metrics.py            # Metric implementations (exact match, regex, etc.)
│   ├── validator.py          # Validation logic with guardrails
│   └── label_translator.py   # Universal label translation system
│
├── optimization/             # Core optimization loop
│   └── optimizer.py          # PromptOptimizer with iterative compression
│
├── prompts/                  # Prompt engineering
│   ├── templates.py          # Structured prompt templates
│   └── guardrails.py         # Semantic guardrails & must-keep enforcement
│
├── utils/                    # Utilities
│   ├── logging_utils.py      # Experiment logging & CSV export
│   └── reproducibility.py    # Seeding, caching, determinism
│
├── visualization/            # Plotting & analysis
│   └── plotting.py           # Pareto frontier plots & dashboards
│
├── scripts/                  # Experiment runner scripts
│   ├── run_prompt_injection.sh
│   ├── run_content_moderation.sh
│   ├── run_safety_guard.sh
│   ├── run_jailbreak.sh
│   └── run_hard_mode.sh
│
├── outputs/                  # Experiment results (auto-generated)
│   ├── *.csv                 # Result logs
│   ├── prompts/              # Saved compressed prompts
│   └── plots/                # Generated visualizations
│
└── tests/                    # Unit tests
    └── ...
```

---

## Configuration

### Task Configuration

Tasks are defined in `config.py` using the `TaskConfig` dataclass:

```python
TaskConfig(
    name="Task Display Name",
    description="What this task does.",
    metric_type=MetricType.EXACT_MATCH,
    dataset_name="huggingface/dataset-name",
    dataset_split="train",
    max_samples=100,
    must_keep_clauses=["required", "keywords", "{input}"],
    baseline_prompt="""Your baseline prompt with {input} placeholder.""",
    eval_config={
        "extract_label": True,
        "valid_labels": ["label1", "label2"],
        "case_sensitive": False
    }
)
```

### Optimization Configuration

Fine-tune the optimization process via `OptimizationConfig`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `tolerance` | Accept if score ≥ baseline - tolerance | `0.05` |
| `max_iterations` | Maximum compression iterations | `20` |
| `patience` | Early stopping patience | `5` |
| `target_compression_ratio` | Target prompt length reduction | `0.5` |
| `num_proposals_per_iteration` | Teacher proposals per round | `3` |
| `enable_objective_switch` | Switch to improvement after compression | `True` |
| `enable_micro_edit_phase` | Fine-tuning phase for recovery | `True` |
| `enable_student_aware_teacher` | Teacher adapts to student model | `True` |
| `hard_mode` | Aggressive, symbol-heavy compression | `False` |

---

## Output Formats

### CSV Logs

Experiments are logged to `outputs/<experiment_name>.csv` with columns:

| Column | Description |
|--------|-------------|
| `task` | Task name |
| `model` | Student model |
| `baseline_score` | Original prompt performance |
| `final_score` | Compressed prompt performance |
| `score_delta` | Performance change |
| `baseline_tokens` | Original prompt length |
| `final_tokens` | Compressed prompt length |
| `compression_ratio` | Length reduction percentage |
| `iterations` | Optimization iterations used |
| `timestamp` | Experiment timestamp |

### Saved Prompts

Compressed prompts are saved to `outputs/prompts/`:
```
<task>_<model>_compressed.txt
<task>_<model>_baseline.txt
```

### Plots

Generated visualizations include:
- **Pareto Frontiers**: Compression vs. Performance trade-off
- **Summary Dashboard**: Cross-task/model comparison
- **Iteration Traces**: Optimization progress over time

---

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for teacher model | **Yes** |
| `HF_TOKEN` | HuggingFace token for gated models | For some models |
| `CUDA_VISIBLE_DEVICES` | Specify GPU devices | No |

---

## Examples

### Basic Compression Run

```bash
python run_compression.py \
    --task prompt_injection_deepset \
    --model Prompt-Guard-86M \
    --max-iterations 10 \
    --tolerance 0.05
```

### Hard Mode Compression

```bash
python run_compression.py \
    --task content_moderation_bells \
    --model Granite-Guardian-38M \
    --hard-mode \
    --target-compression 0.3
```

### Full Benchmark Suite

```bash
python run_compression.py \
    --all-tasks \
    --all-models \
    --output-dir ./benchmark_results \
    --experiment-name full_benchmark_v1
```

---

## Contributing

Contributions are welcome! Please follow these guidelines:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Adding New Tasks

To add a new task, update `TASK_CONFIGS` in `config.py`:

```python
"new_task_name": TaskConfig(
    name="New Task Name",
    description="Task description.",
    metric_type=MetricType.EXACT_MATCH,
    dataset_name="huggingface/dataset",
    must_keep_clauses=["required", "clauses"],
    baseline_prompt="""Your prompt with {input} placeholder.""",
)
```

Then add any custom data transformation logic in `tasks/task_registry.py`.

---

## Citation

If you use PC-ITL in your research, please cite:

```bibtex
@misc{pcitl2026,
  title={PC-ITL: Prompt Compression via Teacher-Guided Iterative Optimization for Small Language Models},
  author={Your Name},
  year={2026},
  publisher={GitHub},
  url={https://github.com/yourusername/pciv2.1}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- OpenAI for GPT-4 teacher model capabilities
- HuggingFace for the Transformers library and model hosting
- Dataset creators for the security classification benchmarks

