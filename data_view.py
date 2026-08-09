import json

with open("data/processed/train_sft.jsonl", "r") as f:
    lines = f.readlines()
    total_len = len(lines)
    print(f"Total dataset entries: {total_len}")
    
    if total_len > 0:
        data = json.loads(lines[0])
        print("=== PROMPT ===")
        print(data["prompt"])
        print("\n=== COMPLETION ===")
        print(data["completion"])
        print("\n=== FULL TEXT ===")
        print(data["text"])