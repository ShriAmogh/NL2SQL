import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from database.sqlite_engine import SQLiteEngine

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "spider"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

def format_sft_prompt(schema: str, question: str, sql: str) -> dict:
    """Formats schema, question, and ground-truth SQL into SFT text format."""
    input_text = f"### Schema:\n{schema}\n\n### Question:\n{question}\n\n### SQL:\n"
    full_text = f"{input_text}{sql}"
    return {
        "prompt": input_text,
        "completion": sql,
        "text": full_text
    }

def prepare_sft_dataset(limit: int = None):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dev_path = DATA_DIR / "dev.json"
    
    if not dev_path.exists():
        raise FileNotFoundError(f"dev.json not found at {dev_path}")

    with open(dev_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if limit:
        records = records[:limit]

    sft_data = []
    print(f"Formatting {len(records)} examples for SFT fine-tuning...")

    for item in records:
        db_id = item["db_id"]
        question = item["question"]
        sql = item["query"]
        db_path = DATA_DIR / "database" / db_id / f"{db_id}.sqlite"
        
        schema = ""
        if db_path.exists():
            try:
                schema = SQLiteEngine.extract_schema(db_path)
            except Exception:
                schema = f"-- Table schema for {db_id}"
        
        sft_item = format_sft_prompt(schema, question, sql)
        sft_data.append(sft_item)

    out_file = PROCESSED_DIR / "train_sft.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for entry in sft_data:
            f.write(json.dumps(entry) + "\n")

    print(f"Saved {len(sft_data)} SFT dataset entries to {out_file}")

if __name__ == "__main__":
    prepare_sft_dataset()
