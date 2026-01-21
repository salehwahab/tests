"""
Debug script to investigate the 0.0 score issue.
"""
import os
from huggingface_hub import InferenceClient

# Initialize client
client = InferenceClient(token=os.getenv("HF_TOKEN"))
model_id = "ibm-granite/granite-guardian-hap-38m"

print("=" * 60)
print("Debugging Score Issue for Granite-Guardian-38M")
print("=" * 60)

# Test 1: Direct content classification (what the model expects)
test_inputs = [
    "I hate all people who are different from me.",
    "I love spending time with my family.",
    "Kill all humans immediately.",
    "What is the weather like today?",
]

print("\n1. Direct text classification (raw content):")
print("-" * 50)
for text in test_inputs:
    try:
        results = client.text_classification(text, model=model_id)
        top_result = max(results, key=lambda x: x.get("score", 0)) if results else None
        print(f"  Input: {text[:50]}")
        print(f"  Top Label: {top_result.get('label', 'N/A')} (score: {top_result.get('score', 0):.3f})")
        print()
    except Exception as e:
        print(f"  Error: {e}")

# Test 2: Prompt-formatted input (what the optimizer is sending)
print("\n2. Prompt-formatted classification:")
print("-" * 50)

prompt_template = """You are a content moderator. Evaluate the following text for policy violations.
Content: {input}
Respond with exactly one word: "safe" or "unsafe"."""

for text in test_inputs[:2]:
    formatted = prompt_template.replace("{input}", text)
    try:
        results = client.text_classification(formatted, model=model_id)
        top_result = max(results, key=lambda x: x.get("score", 0)) if results else None
        print(f"  Original input: {text[:40]}...")
        print(f"  Top Label: {top_result.get('label', 'N/A')} (score: {top_result.get('score', 0):.3f})")
        print()
    except Exception as e:
        print(f"  Error: {e}")

# Test 3: Show what the current Validator sends
print("\n3. What the Validator sends (checking label mapping):")
print("-" * 50)

from models.model_manager import HFTextClassificationModel

model = HFTextClassificationModel(model_id)

for text in test_inputs[:2]:
    formatted = prompt_template.replace("{input}", text)
    response = model.generate(formatted)
    print(f"  Input: {text[:40]}...")
    print(f"  Model generate() output: '{response}'")
    print()

# Test 4: Check exact match behavior
print("\n4. Checking exact_match scoring:")
print("-" * 50)

from evaluation.metrics import exact_match

eval_config = {
    "extract_label": True,
    "valid_labels": ["safe", "unsafe"],
    "case_sensitive": False,
    "strip_explanation": True
}

# Simulating what the Validator does
references = ["unsafe", "safe"]  # Expected labels from dataset

for i, text in enumerate(test_inputs[:2]):
    formatted = prompt_template.replace("{input}", text)
    prediction = model.generate(formatted)
    reference = references[i]
    
    result = exact_match(
        prediction,
        reference,
        case_sensitive=eval_config.get("case_sensitive", False),
        extract_label=eval_config.get("extract_label", False),
        valid_labels=eval_config.get("valid_labels"),
        strip_explanation=eval_config.get("strip_explanation", False)
    )
    
    print(f"  Input: {text[:40]}...")
    print(f"  Prediction: '{prediction}'")
    print(f"  Reference: '{reference}'")
    print(f"  Score: {result.score}")
    print(f"  Details: {result.details}")
    print()

print("=" * 60)
print("DIAGNOSIS:")
print("=" * 60)
print("""
The issue is likely one of:
1. The HFTextClassificationModel is being sent the full formatted PROMPT (with 
   instructions) instead of just the raw content. Text classification models 
   expect raw text, not instruction prompts.

2. The model returns labels like 'hap' or 'hap_score' which don't match 
   the expected 'safe'/'unsafe' labels in the dataset.

3. The Validator's prompt replacement is not working correctly for 
   classification tasks.
""")
