#!/bin/bash
# =============================================================================
# Test Granite-Guardian-38M on content_moderation_bells
# This is the only remaining model that can be tested via HF API
# =============================================================================

cd /home/saleh/tests

# Load environment variables
set -a
source .env
set +a

source venv/bin/activate 2>/dev/null || true

echo "🧪 Testing Granite-Guardian-38M on content_moderation_bells"
echo "============================================================"

python run_compression.py \
    --task content_moderation_bells \
    --model Granite-Guardian-38M \
    --max-iterations 5 \
    --tolerance 0.05 \
    --max-samples 50 \
    --output-dir ./outputs \
    --experiment-name moderation_bells_granite \
    --verbose

echo ""
echo "✅ Granite-Guardian-38M test complete!"
