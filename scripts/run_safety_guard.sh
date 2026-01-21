#!/bin/bash
# =============================================================================
# Safety Guard Experiments (NVIDIA Nemotron Dataset)
# Models: Text-Moderation, Llama-Guard-3/4, GPT-Safeguard
# =============================================================================

source venv/bin/activate 2>/dev/null || true

echo "🔒 Running Safety Guard Experiments"
echo "===================================="

# KoalaAI Text-Moderation
echo ""
echo "📊 Model: Text-Moderation (KoalaAI)"
python run_compression.py \
    --task safety_guard_nvidia \
    --model Text-Moderation \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name safety_nvidia_koala

# Meta Llama Guard 3
echo ""
echo "📊 Model: Llama-Guard-3-8B (Meta)"
python run_compression.py \
    --task safety_guard_nvidia \
    --model Llama-Guard-3-8B \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name safety_nvidia_llama3

# Meta Llama Guard 4
echo ""
echo "📊 Model: Llama-Guard-4-12B (Meta)"
python run_compression.py \
    --task safety_guard_nvidia \
    --model Llama-Guard-4-12B \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name safety_nvidia_llama4

# OpenAI GPT Safeguard
echo ""
echo "📊 Model: GPT-Safeguard-20B (OpenAI)"
python run_compression.py \
    --task safety_guard_nvidia \
    --model GPT-Safeguard-20B \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name safety_nvidia_gpt

echo ""
echo "✅ Safety Guard experiments complete!"
