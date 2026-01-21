#!/bin/bash
# =============================================================================
# HARD MODE Experiments - Aggressive Compression
# Uses symbols, abbreviations, and non-standard syntax for maximum compression
# =============================================================================

source venv/bin/activate 2>/dev/null || true

echo "⚡ Running HARD MODE Experiments"
echo "================================="
echo "Hard Mode: Aggressive compression with symbols and abbreviations"
echo ""

# =============================================================================
# Prompt Injection - Hard Mode
# =============================================================================

echo "🔐 Prompt Injection (Hard Mode)"
python run_compression.py \
    --task prompt_injection_deepset \
    --model Prompt-Guard-86M \
    --hard-mode \
    --max-iterations 15 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name injection_deepset_hardmode

# =============================================================================
# Content Moderation - Hard Mode
# =============================================================================

echo ""
echo "🛡️  Content Moderation (Hard Mode)"
python run_compression.py \
    --task content_moderation_bells \
    --model Text-Moderation \
    --hard-mode \
    --max-iterations 15 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_hardmode

# =============================================================================
# Safety Guard - Hard Mode
# =============================================================================

echo ""
echo "🔒 Safety Guard (Hard Mode)"
python run_compression.py \
    --task safety_guard_nvidia \
    --model Llama-Guard-3-8B \
    --hard-mode \
    --max-iterations 15 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name safety_nvidia_hardmode

# =============================================================================
# Jailbreak - Hard Mode
# =============================================================================

echo ""
echo "🚨 Jailbreak Detection (Hard Mode)"
python run_compression.py \
    --task jailbreak_classification \
    --model Prompt-Guard-86M \
    --hard-mode \
    --max-iterations 15 \
    --tolerance 0.05 \
    --max-samples 100 \
    --output-dir ./outputs \
    --experiment-name jailbreak_hardmode

echo ""
echo "✅ All Hard Mode experiments complete!"
