#!/usr/bin/env python3
"""
Test script to validate model-task compatibility checking.
"""

from config import is_compatible, get_compatible_models, get_compatible_tasks

def test_compatibility():
    """Test the compatibility validation logic."""
    print("="*60)
    print("Testing Model-Task Compatibility Validation")
    print("="*60)

    # Test case 1: Compatible pair
    print("\n1. Testing COMPATIBLE pair:")
    model = "Text-Moderation"
    task = "content_moderation_bells"
    result = is_compatible(model, task)
    print(f"   {model} + {task}: {'✓ Compatible' if result else '✗ Incompatible'}")
    assert result == True, f"Expected {model} + {task} to be compatible"

    # Test case 2: Incompatible pair
    print("\n2. Testing INCOMPATIBLE pair:")
    model = "Prompt-Guard-86M"
    task = "content_moderation_bells"
    result = is_compatible(model, task)
    print(f"   {model} + {task}: {'✓ Compatible' if result else '✗ Incompatible'}")
    assert result == False, f"Expected {model} + {task} to be incompatible"

    # Test case 3: Get compatible models for a task
    print("\n3. Getting compatible models for task:")
    task = "content_moderation_bells"
    compatible = get_compatible_models(task)
    print(f"   Task '{task}' compatible with:")
    for m in compatible:
        print(f"     - {m}")
    assert "Text-Moderation" in compatible
    assert "Prompt-Guard-86M" not in compatible

    # Test case 4: Get compatible tasks for a model
    print("\n4. Getting compatible tasks for model:")
    model = "Prompt-Guard-86M"
    compatible = get_compatible_tasks(model)
    print(f"   Model '{model}' compatible with:")
    for t in compatible:
        print(f"     - {t}")
    assert "prompt_injection_deepset" in compatible
    assert "content_moderation_bells" not in compatible

    # Test case 5: Another compatible pair
    print("\n5. Testing another COMPATIBLE pair:")
    model = "Granite-Guardian-38M"
    task = "content_moderation_bells"
    result = is_compatible(model, task)
    print(f"   {model} + {task}: {'✓ Compatible' if result else '✗ Incompatible'}")
    assert result == True, f"Expected {model} + {task} to be compatible"

    print("\n" + "="*60)
    print("✓ All compatibility tests passed!")
    print("="*60)

if __name__ == "__main__":
    test_compatibility()
