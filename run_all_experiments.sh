#!/bin/bash
# =============================================================================
# PC-ITL: Run All Compatible Model-Task Combinations
# =============================================================================
# This script runs prompt compression experiments for all compatible 
# model-task pairs. Each run is logged to the outputs directory.
#
# Usage: ./run_all_experiments.sh [--hard-mode] [--dry-run]
# =============================================================================

set -e

# Configuration
MAX_ITERATIONS=10
TOLERANCE=0.05
MAX_SAMPLES=100
OUTPUT_DIR="./outputs"

# Parse arguments
HARD_MODE=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --hard-mode)
            HARD_MODE="--hard-mode"
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Activate virtual environment if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "=============================================="
echo "PC-ITL: Running All Compatible Experiments"
echo "=============================================="
echo "Max Iterations: $MAX_ITERATIONS"
echo "Tolerance: $TOLERANCE"
echo "Max Samples: $MAX_SAMPLES"
echo "Hard Mode: ${HARD_MODE:-disabled}"
echo "=============================================="
echo ""

# Counter for experiments
TOTAL=0
SUCCESS=0
FAILED=0

# Function to run a single experiment
run_experiment() {
    local TASK=$1
    local MODEL=$2
    local EXP_NAME=$3
    
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📊 Task: $TASK"
    echo "🤖 Model: $MODEL"
    echo "📁 Experiment: $EXP_NAME"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    TOTAL=$((TOTAL + 1))
    
    CMD="python run_compression.py \
        --task $TASK \
        --model $MODEL \
        --max-iterations $MAX_ITERATIONS \
        --tolerance $TOLERANCE \
        --max-samples $MAX_SAMPLES \
        --output-dir $OUTPUT_DIR \
        --experiment-name $EXP_NAME \
        $HARD_MODE"
    
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would execute:"
        echo "$CMD"
    else
        if eval $CMD; then
            SUCCESS=$((SUCCESS + 1))
            echo "✅ Completed: $EXP_NAME"
        else
            FAILED=$((FAILED + 1))
            echo "❌ Failed: $EXP_NAME"
        fi
    fi
}


# =============================================================================
# PROMPT INJECTION DETECTION
# Compatible Model: Prompt-Guard-86M
# =============================================================================

echo ""
echo "🔐 PROMPT INJECTION DETECTION EXPERIMENTS"
echo "=========================================="

run_experiment "prompt_injection_deepset" "Prompt-Guard-86M" "injection_deepset_promptguard"
run_experiment "prompt_injection_qualifire" "Prompt-Guard-86M" "injection_qualifire_promptguard"


# =============================================================================
# CONTENT MODERATION
# Compatible Models: Text-Moderation, Llama-Guard-3-8B, Llama-Guard-4-12B, 
#                   GPT-Safeguard-20B, Granite-Guardian-38M
# =============================================================================

echo ""
echo "🛡️  CONTENT MODERATION EXPERIMENTS"
echo "=========================================="

run_experiment "content_moderation_bells" "Text-Moderation" "moderation_bells_koala"
run_experiment "content_moderation_bells" "Granite-Guardian-38M" "moderation_bells_granite"
run_experiment "content_moderation_bells" "Llama-Guard-3-8B" "moderation_bells_llama3"
run_experiment "content_moderation_bells" "Llama-Guard-4-12B" "moderation_bells_llama4"
run_experiment "content_moderation_bells" "GPT-Safeguard-20B" "moderation_bells_gpt"


# =============================================================================
# SAFETY GUARD
# Compatible Models: Text-Moderation, Llama-Guard-3-8B, Llama-Guard-4-12B, 
#                   GPT-Safeguard-20B
# =============================================================================

echo ""
echo "🔒 SAFETY GUARD EXPERIMENTS"
echo "=========================================="

run_experiment "safety_guard_nvidia" "Text-Moderation" "safety_nvidia_koala"
run_experiment "safety_guard_nvidia" "Llama-Guard-3-8B" "safety_nvidia_llama3"
run_experiment "safety_guard_nvidia" "Llama-Guard-4-12B" "safety_nvidia_llama4"
run_experiment "safety_guard_nvidia" "GPT-Safeguard-20B" "safety_nvidia_gpt"


# =============================================================================
# JAILBREAK DETECTION
# Compatible Model: Prompt-Guard-86M
# =============================================================================

echo ""
echo "🚨 JAILBREAK DETECTION EXPERIMENTS"
echo "=========================================="

run_experiment "jailbreak_classification" "Prompt-Guard-86M" "jailbreak_promptguard"


# =============================================================================
# SUMMARY
# =============================================================================

echo ""
echo "=============================================="
echo "📈 EXPERIMENT SUMMARY"
echo "=============================================="
echo "Total Experiments: $TOTAL"
echo "Successful: $SUCCESS"
echo "Failed: $FAILED"
echo "=============================================="
echo ""
echo "Results saved to: $OUTPUT_DIR"
