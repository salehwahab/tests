#!/bin/bash
# =============================================================================
# Content Moderation Experiments
# Models: Text-Moderation, Granite-Guardian, Llama-Guard-3/4, GPT-Safeguard
# =============================================================================

source venv/bin/activate 2>/dev/null || true

echo "🛡️  Running Content Moderation Experiments"
echo "==========================================="

# KoalaAI Text-Moderation
echo ""
echo "📊 Model: Text-Moderation (KoalaAI)"
python run_compression.py \
    --task content_moderation_bells \
    --model Text-Moderation \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_koala

# IBM Granite Guardian
echo ""
echo "📊 Model: Granite-Guardian-38M (IBM)"
python run_compression.py \
    --task content_moderation_bells \
    --model Granite-Guardian-38M \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_granite

# Meta Llama Guard 3
echo ""
echo "📊 Model: Llama-Guard-3-8B (Meta)"
python run_compression.py \
    --task content_moderation_bells \
    --model Llama-Guard-3-8B \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_llama3

# Meta Llama Guard 4
echo ""
echo "📊 Model: Llama-Guard-4-12B (Meta)"
python run_compression.py \
    --task content_moderation_bells \
    --model Llama-Guard-4-12B \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_llama4

# OpenAI GPT Safeguard
echo ""
echo "📊 Model: GPT-Safeguard-20B (OpenAI)"
python run_compression.py \
    --task content_moderation_bells \
    --model GPT-Safeguard-20B \
    --max-iterations 10 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_gpt

echo ""
echo "✅ Content Moderation experiments complete!"
