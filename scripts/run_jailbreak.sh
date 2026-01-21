#!/bin/bash
# =============================================================================
# Jailbreak Detection Experiments
# Model: Prompt-Guard-86M (specifically designed for adversarial prompts)
# =============================================================================

source venv/bin/activate 2>/dev/null || true

echo "🚨 Running Jailbreak Detection Experiments"
echo "==========================================="

# Jailbreak Classification
echo ""
echo "📊 Task: jailbreak_classification"
python run_compression.py \
    --task jailbreak_classification \
    --model Prompt-Guard-86M \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name jailbreak_promptguard

echo ""
echo "✅ Jailbreak Detection experiments complete!"
