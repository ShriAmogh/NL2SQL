import sys
import json
import os
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Add project root directory to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from tabulate import tabulate
from database.sqlite_engine import SQLiteEngine

class ExecutionAccuracyEvaluator:
    """Evaluates whether model-generated SQL produces identical execution results to reference SQL."""

    @staticmethod
    def normalize_value(val: Any) -> Any:
        """Normalizes scalar types for comparison (floats, strings, None)."""
        if val is None:
            return None
        if isinstance(val, float):
            return round(val, 4)
        if isinstance(val, str):
            return val.strip().lower()
        return val

    @staticmethod
    def normalize_row(row: Tuple[Any, ...]) -> Tuple[Any, ...]:
        return tuple(ExecutionAccuracyEvaluator.normalize_value(v) for v in row)

    @staticmethod
    def evaluate(db_path: str, ref_sql: str, model_sql: str) -> Dict[str, Any]:
        """
        Executes reference SQL and model SQL on the target SQLite database,
        then evaluates execution accuracy.
        """
        ref_res = SQLiteEngine.execute_query(db_path, ref_sql)
        model_res = SQLiteEngine.execute_query(db_path, model_sql)

        if not ref_res["success"]:
            return {
                "match": False,
                "status": "REFERENCE_SQL_ERROR",
                "ref_error": ref_res["error"],
                "model_error": model_res.get("error"),
                "ref_rows_count": 0,
                "model_rows_count": model_res.get("row_count", 0),
                "ref_rows": [],
                "model_rows": model_res.get("rows", [])
            }

        if not model_res["success"]:
            return {
                "match": False,
                "status": "MODEL_SQL_ERROR",
                "ref_error": None,
                "model_error": model_res["error"],
                "ref_rows_count": ref_res["row_count"],
                "model_rows_count": 0,
                "ref_rows": ref_res["rows"],
                "model_rows": []
            }

        # Normalize rows
        ref_rows = [ExecutionAccuracyEvaluator.normalize_row(r) for r in ref_res["rows"]]
        model_rows = [ExecutionAccuracyEvaluator.normalize_row(r) for r in model_res["rows"]]

        # Exact Match Check
        exact_match = (ref_sql.strip().lower() == model_sql.strip().lower())

        # Check if query contains ORDER BY
        has_order_by = "ORDER BY" in ref_sql.upper() or "ORDER BY" in model_sql.upper()

        # Set Match Check (ignore order unless ORDER BY is in query)
        if has_order_by:
            match = (ref_rows == model_rows)
            status = "EXACT_MATCH" if match else "ORDER_MISMATCH"
        else:
            match = (sorted(ref_rows) == sorted(model_rows))
            status = "BAG_MATCH" if match else ("ROW_COUNT_MISMATCH" if len(ref_rows) != len(model_rows) else "CONTENT_MISMATCH")

        return {
            "match": match,
            "exact_sql_match": exact_match,
            "status": status,
            "ref_rows_count": len(ref_rows),
            "model_rows_count": len(model_rows),
            "ref_rows": ref_res["rows"],
            "model_rows": model_res.get("rows", []),
            "model_error": model_res.get("error")
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SQL Execution Accuracy & Gemini LLM Judge on Dataset")
    parser.add_argument("--dataset", type=str, choices=["custom_hard", "spider_dev"], default="custom_hard", help="Dataset preset mode")
    parser.add_argument("--dataset-path", type=str, help="Custom JSON dataset filepath")
    parser.add_argument("--output", type=str, default="execution_accuracy_results.json", help="Path to save execution results JSON")
    parser.add_argument("--skip-gemini", action="store_true", help="Skip Gemini LLM evaluation")
    args = parser.parse_args()

    if args.dataset_path:
        ds_path = ROOT_DIR / args.dataset_path
    elif args.dataset == "spider_dev":
        ds_path = ROOT_DIR / "data" / "spider" / "dev.json"
    else:
        ds_path = ROOT_DIR / "data" / "custom_hard_benchmark.json"

    out_path = ROOT_DIR / args.output

    # Initialize Model Runners
    from models.ollama_runner import OllamaBaseRunner
    from models.lora_runner import LoRAModelRunner
    from evaluation.gemini_evaluator import GeminiEvaluator

    print("1. Initializing Base Model (qwen2.5:1.5b)...")
    base_runner = OllamaBaseRunner("qwen2.5:1.5b")

    lora_path = ROOT_DIR / "models" / "adapters" / "lora_16bit"
    lora_runner = None
    if lora_path.exists() and (lora_path / "adapter_config.json").exists():
        print(f"2. Initializing LoRA (16-bit) Model from {lora_path}...")
        try:
            lora_runner = LoRAModelRunner(lora_path)
        except Exception as e:
            print(f"Warning: Could not load LoRA model: {e}")

    qlora_path = ROOT_DIR / "models" / "adapters" / "qlora_4bit"
    qlora_runner = None
    if qlora_path.exists() and (qlora_path / "adapter_config.json").exists():
        print(f"3. Initializing QLoRA (4-bit) Model from {qlora_path}...")
        try:
            qlora_runner = LoRAModelRunner(qlora_path)
        except Exception as e:
            print(f"Warning: Could not load QLoRA model: {e}")

    # Gemini LLM Judge
    gemini_evaluator = None
    if not args.skip_gemini and os.getenv("GEMINI_API_KEY"):
        print("4. Initializing Gemini API Evaluator...")
        try:
            gemini_evaluator = GeminiEvaluator(model="gemini-2.5-flash")
        except Exception as e:
            print(f"Warning: Gemini Evaluator initialization failed: {e}")

    print(f"\n=== Running Full Execution & Gemini Evaluation on Dataset: {ds_path.name} ===")

    if not ds_path.exists():
        print(f"Error: Dataset path {ds_path} does not exist.")
    else:
        with open(ds_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        print(f"Evaluating {len(records)} test queries...\n")
        base_matches, lora_matches, qlora_matches = 0, 0, 0
        base_scores, lora_scores, qlora_scores = [], [], []
        eval_results = []

        for idx, item in enumerate(records, 1):
            db_id = item["db_id"]
            db_path = ROOT_DIR / "data" / "spider" / "database" / db_id / f"{db_id}.sqlite"
            ref_sql = item["query"]
            question = item.get("question", "")
            difficulty = item.get("difficulty", "N/A")
            schema = item.get("schema") or (SQLiteEngine.extract_schema(db_path) if db_path.exists() else "")

            if not db_path.exists():
                print(f"[{idx}/{len(records)}] DB {db_id} not found at {db_path}, skipping...")
                continue

            print(f"\n--- [{idx}/{len(records)}] [Difficulty: {difficulty}] DB: {db_id} ---")
            print(f"Question: {question}")

            # 1. Execute Reference Query on SQLite
            ref_res = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, ref_sql)
            ref_rows = ref_res.get("ref_rows", [])

            # 2. Execute Base Model
            base_sql = base_runner.generate_sql(question, schema)
            base_eval = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, base_sql)
            if base_eval["match"]:
                base_matches += 1

            # 3. Execute LoRA Model
            lora_sql = lora_runner.generate_sql(question, schema) if lora_runner else "-- Model not trained"
            lora_eval = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, lora_sql) if lora_runner else {"match": False, "status": "NOT_AVAILABLE", "model_rows": []}
            if lora_eval["match"]:
                lora_matches += 1

            # 4. Execute QLoRA Model
            qlora_sql = qlora_runner.generate_sql(question, schema) if qlora_runner else "-- Model not trained"
            qlora_eval = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, qlora_sql) if qlora_runner else {"match": False, "status": "NOT_AVAILABLE", "model_rows": []}
            if qlora_eval["match"]:
                qlora_matches += 1

            print(f"  [Base SQL] : {base_sql} (Match: {base_eval['match']} | Status: {base_eval.get('status')})")
            print(f"  [LoRA SQL] : {lora_sql} (Match: {lora_eval['match']} | Status: {lora_eval.get('status')})")

            # 5. Gemini LLM Judge Evaluation comparing reference output with model outputs
            gemini_res = None
            if gemini_evaluator:
                gemini_res = gemini_evaluator.evaluate_all_three_models(
                    question=question,
                    schema=schema,
                    ref_sql=ref_sql,
                    ref_rows=ref_rows,
                    base_eval={"sql": base_sql, "execution": base_eval},
                    lora_eval={"sql": lora_sql, "execution": lora_eval},
                    qlora_eval={"sql": qlora_sql, "execution": qlora_eval}
                )
                base_scores.append(gemini_res["base_eval"].get("score", 0))
                lora_scores.append(gemini_res["lora_eval"].get("score", 0))
                qlora_scores.append(gemini_res["qlora_eval"].get("score", 0))

            entry = {
                "id": idx,
                "db_id": db_id,
                "question": question,
                "difficulty": difficulty,
                "ref_sql": ref_sql,
                "ref_execution_output_rows": ref_rows,
                "base_model": {
                    "sql": base_sql,
                    "execution_match": base_eval.get("match", False),
                    "execution_status": base_eval.get("status"),
                    "execution_output_rows": base_eval.get("model_rows", []),
                    "gemini_eval": gemini_res["base_eval"] if gemini_res else None
                },
                "lora_model": {
                    "sql": lora_sql,
                    "execution_match": lora_eval.get("match", False),
                    "execution_status": lora_eval.get("status"),
                    "execution_output_rows": lora_eval.get("model_rows", []),
                    "gemini_eval": gemini_res["lora_eval"] if gemini_res else None
                },
                "qlora_model": {
                    "sql": qlora_sql,
                    "execution_match": qlora_eval.get("match", False),
                    "execution_status": qlora_eval.get("status"),
                    "execution_output_rows": qlora_eval.get("model_rows", []),
                    "gemini_eval": gemini_res["qlora_eval"] if gemini_res else None
                }
            }
            eval_results.append(entry)

        total = len(eval_results)
        avg_base_score = sum(base_scores) / len(base_scores) if base_scores else 0
        avg_lora_score = sum(lora_scores) / len(lora_scores) if lora_scores else 0
        avg_qlora_score = sum(qlora_scores) / len(qlora_scores) if qlora_scores else 0

        print("\n" + "="*70)
        print("                      EVALUATION SUMMARY")
        print("="*70)

        summary_table = [
            ["Model Variant", "Execution Accuracy", "Accuracy %", "Avg Gemini Score (0-10)"],
            ["Base SLM (qwen2.5:1.5b)", f"{base_matches}/{total}", f"{(base_matches/total)*100:.1f}%" if total else "0%", f"{avg_base_score:.2f}"],
            ["LoRA Model (16-bit)", f"{lora_matches}/{total}", f"{(lora_matches/total)*100:.1f}%" if total else "0%", f"{avg_lora_score:.2f}"],
            ["QLoRA Model (4-bit)", f"{qlora_matches}/{total}", f"{(qlora_matches/total)*100:.1f}%" if total else "0%", f"{avg_qlora_score:.2f}"]
        ]
        print(tabulate(summary_table, headers="firstrow", tablefmt="github"))

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, indent=2)
        print(f"\nDetailed execution outputs saved to: {out_path}")
