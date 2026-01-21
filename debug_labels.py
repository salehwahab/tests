#!/usr/bin/env python3
"""Debug script to check model outputs vs expected labels."""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from models import ModelManager
from tasks import load_task_data

# Load a few samples
print("Loading data...")
data = load_task_data("prompt_injection_deepset", max_samples=10)

# Load model
print("Loading model...")
manager = ModelManager()
model = manager.get_student("Text-Moderation")

print("\n" + "="*80)
print("CHECKING MODEL OUTPUT vs EXPECTED LABELS")
print("="*80 + "\n")

for i, sample in enumerate(data[:5]):
    input_text = sample["input"]
    expected_label = sample["label"]
    
    # Get model prediction
    prediction = model.generate(input_text)
    
    match = "✓" if prediction.lower() == expected_label.lower() else "✗"
    
    print(f"Sample {i+1}:")
    print(f"  Input (first 80 chars): {input_text[:80]}...")
    print(f"  Expected: '{expected_label}'")
    print(f"  Model output: '{prediction}'")
    print(f"  Match: {match}")
    print()

print("="*80)
