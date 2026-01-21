
import sys
import os
from collections import defaultdict
import random
from datasets import load_dataset

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import TASK_CONFIGS
from tasks.task_registry import _transform_data

def get_balanced_few_shot(task_name, num_per_label=1):
    print(f"Fetching samples for {task_name}...")
    task_config = TASK_CONFIGS[task_name]
    
    try:
        # Load raw dataset directly to debug if needed
        dataset = load_dataset(task_config.dataset_name, split="train", streaming=True)
        # Take first 500 to find enough samples
        data_list = list(dataset.take(500))
        
        # Transform using registry logic
        transformed_data = _transform_data(task_name, data_list)
        
    except Exception as e:
        print(f"Error loading data for {task_name}: {e}")
        return ""

    by_label = defaultdict(list)
    for item in transformed_data:
        label = str(item['label']).lower().strip()
        # Clean input for prompt (strip whitespace)
        inp = item['input'].strip()
        if inp and label:
            by_label[label].append(inp)

    output_text = []
    
    # Sort labels to ensure deterministic order
    sorted_labels = sorted(by_label.keys())
    
    print(f"Found labels: {sorted_labels}")
    
    for label in sorted_labels:
        inputs = by_label[label]
        if not inputs:
            continue
            
        # Pick random samples
        selected = random.sample(inputs, min(len(inputs), num_per_label))
        
        for inp in selected:
            # Format nicely
            entry = f"Input:\n{inp}\nLabel: {label}"
            output_text.append(entry)
            
    return "\n\n".join(output_text)

def main():
    random.seed(42)
    tasks_to_update = ["jailbreak_classification", "code_vulnerability", "siem_classification"]
    
    with open("samples.txt", "w") as f:
        for task_name in tasks_to_update:
            if task_name not in TASK_CONFIGS:
                continue
                
            f.write(f"\n{'='*40}\nTask: {task_name}\n{'='*40}\n")
            
            # 2 examples for binary, 1 for multi-class to save tokens
            count = 2 if task_name in ["jailbreak_classification", "code_vulnerability"] else 1
            
            examples = get_balanced_few_shot(task_name, num_per_label=count)
            f.write("--- SHOWING GENERATED EXAMPLES ---\n")
            f.write(examples + "\n")
            f.write("----------------------------------\n")
            
    print("Done writing to samples.txt")

if __name__ == "__main__":
    main()
