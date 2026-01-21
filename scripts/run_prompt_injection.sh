#!/bin/bash
# =============================================================================
# Prompt Injection Detection Experiments
# Model: Prompt-Guard-86M (specifically designed for injection detection)
# =============================================================================

source venv/bin/activate 2>/dev/null || true

echo "🔐 Running Prompt Injection Detection Experiments"
echo "=================================================="

# Deepset Prompt Injection Dataset
echo ""
echo "📊 Task: prompt_injection_deepset"
python run_compression.py \
    --task prompt_injection_deepset \
    --model Prompt-Guard-86M \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name injection_deepset_promptguard

# Qualifire Prompt Injection Benchmark
echo ""
echo "📊 Task: prompt_injection_qualifire"
python run_compression.py \
    --task prompt_injection_qualifire \
    --model Prompt-Guard-86M \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name injection_qualifire_promptguard

echo ""
echo "✅ Prompt Injection experiments complete!"
