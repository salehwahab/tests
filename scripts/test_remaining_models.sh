#!/bin/bash
# =============================================================================
# Test Remaining Models for HIGH PRIORITY TODO
# Tests: Llama-Guard-3-8B, Llama-Guard-4-12B, Granite-Guardian-38M, GPT-Safeguard-20B
# =============================================================================

cd /home/saleh/tests

# Load environment variables
set -a
source .env
set +a

source venv/bin/activate 2>/dev/null || true

echo "🧪 Testing Remaining Models on content_moderation_bells"
echo "======================================================="

# Llama-Guard-3-8B
echo ""
echo "📊 Model 1/4: Llama-Guard-3-8B (Meta)"
python run_compression.py \
    --task content_moderation_bells \
    --model Llama-Guard-3-8B \
    --max-iterations 5 \
    --tolerance 0.05 \
    --max-samples 50 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_llama3

# Llama-Guard-4-12B
echo ""
echo "📊 Model 2/4: Llama-Guard-4-12B (Meta)"
python run_compression.py \
    --task content_moderation_bells \
    --model Llama-Guard-4-12B \
    --max-iterations 5 \
    --tolerance 0.05 \
    --max-samples 50 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_llama4

# Granite-Guardian-38M
echo ""
echo "📊 Model 3/4: Granite-Guardian-38M (IBM)"
python run_compression.py \
    --task content_moderation_bells \
    --model Granite-Guardian-38M \
    --max-iterations 5 \
    --tolerance 0.05 \
    --max-samples 50 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_granite

# GPT-Safeguard-20B
echo ""
echo "📊 Model 4/4: GPT-Safeguard-20B (OpenAI)"
python run_compression.py \
    --task content_moderation_bells \
    --model GPT-Safeguard-20B \
    --max-iterations 5 \
    --tolerance 0.05 \
    --max-samples 50 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_gpt

echo ""
echo "✅ All remaining model tests complete!"
