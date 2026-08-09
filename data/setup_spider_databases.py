import json
import sqlite3
import shutil
from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent / "spider"

def build_sqlite_from_tables(tables_json_path: Path):
    with open(tables_json_path, "r", encoding="utf-8") as f:
        db_schemas = json.load(f)

    db_dir = DATA_DIR / "database"
    db_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating SQLite databases in {db_dir} for {len(db_schemas)} schemas...")

    for db_info in db_schemas:
        db_id = db_info["db_id"]
        target_db_folder = db_dir / db_id
        target_db_folder.mkdir(parents=True, exist_ok=True)
        sqlite_file = target_db_folder / f"{db_id}.sqlite"

        # Remove existing if empty
        if sqlite_file.exists():
            sqlite_file.unlink()

        conn = sqlite3.connect(sqlite_file)
        cursor = conn.cursor()

        tables = db_info["table_names_original"]
        cols_orig = db_info["column_names_original"]
        col_types = db_info["column_types"]
        primary_keys = set(db_info.get("primary_keys", []))
        foreign_keys = db_info.get("foreign_keys", [])

        # Map column index -> table index, column name, column type
        table_columns = {t_idx: [] for t_idx in range(len(tables))}

        for col_idx, (t_idx, col_name) in enumerate(cols_orig):
            if t_idx == -1:  # "*" column placeholder
                continue
            ctype = col_types[col_idx].upper() if col_idx < len(col_types) else "TEXT"
            if ctype in ("TIME", "DATE", "DATETIME"):
                ctype = "TEXT"
            elif ctype in ("NUMBER", "DECIMAL", "FLOAT", "DOUBLE", "INT", "INTEGER"):
                ctype = "REAL" if "DECIMAL" in ctype or "FLOAT" in ctype or "DOUBLE" in ctype else "INTEGER"

            is_pk = col_idx in primary_keys
            table_columns[t_idx].append({
                "name": col_name,
                "type": ctype,
                "is_pk": is_pk,
                "col_idx": col_idx
            })

        for t_idx, table_name in enumerate(tables):
            cols = table_columns[t_idx]
            if not cols:
                continue

            col_defs = []
            for c in cols:
                def_str = f'"{c["name"]}" {c["type"]}'
                if c["is_pk"]:
                    def_str += " PRIMARY KEY"
                col_defs.append(def_str)

            create_sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" (\n  ' + ",\n  ".join(col_defs) + "\n);"
            try:
                cursor.execute(create_sql)
            except Exception as e:
                print(f"Error creating table {table_name} in DB {db_id}: {e}")

        conn.commit()
        conn.close()

    print("SQLite databases constructed successfully.")

def setup_spider_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save dev questions from HF dataset
    print("Loading Spider dataset from Hugging Face...")
    hf_dataset = load_dataset("xlangai/spider")
    
    dev_records = []
    for item in hf_dataset["validation"]:
        dev_records.append({
            "db_id": item["db_id"],
            "question": item["question"],
            "query": item["query"]
        })
        
    dev_json_path = DATA_DIR / "dev.json"
    with open(dev_json_path, "w", encoding="utf-8") as f:
        json.dump(dev_records, f, indent=2)
    print(f"Saved {len(dev_records)} validation questions to {dev_json_path}")

    # Copy tables.json from test_suite
    tables_src = Path("/tmp/test_suite/tables.json")
    tables_dst = DATA_DIR / "tables.json"
    if tables_src.exists():
        shutil.copy(tables_src, tables_dst)

    if tables_dst.exists():
        build_sqlite_from_tables(tables_dst)

if __name__ == "__main__":
    setup_spider_data()
