import os
import sys
import json
import random
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from tabulate import tabulate
from database.sqlite_engine import SQLiteEngine
from models.ollama_runner import OllamaBaseRunner
from models.lora_runner import LoRAModelRunner
from evaluation.execution_accuracy import ExecutionAccuracyEvaluator
from evaluation.gemini_evaluator import GeminiEvaluator

CONFIG_PATH = ROOT_DIR / "config.json"

def load_config() -> dict:
    """Loads configuration settings from config.json or returns default values."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not parse config.json ({e}), using default settings.")
    return {}

def load_evaluation_dataset(dataset_type: str, custom_path: str, spider_path: str, sample_size: int, seed: int) -> list:
    """Loads evaluation dataset entries based on dataset_type."""
    records = []
    
    if dataset_type in ("custom_hard", "combined"):
        c_path = ROOT_DIR / custom_path
        if c_path.exists():
            with open(c_path, "r", encoding="utf-8") as f:
                records.extend(json.load(f))
            print(f"Loaded {len(records)} custom hard test records from {c_path}")
        else:
            print(f"Warning: Custom dataset not found at {c_path}")

    if dataset_type in ("spider_dev", "combined"):
        s_path = ROOT_DIR / spider_path
        if s_path.exists():
            with open(s_path, "r", encoding="utf-8") as f:
                spider_records = json.load(f)
            random.seed(seed)
            sampled_spider = random.sample(spider_records, min(sample_size, len(spider_records)))
            records.extend(sampled_spider)
            print(f"Loaded {len(sampled_spider)} Spider dev records from {s_path}")
        else:
            print(f"Warning: Spider dev dataset not found at {s_path}")

    return records

def run_benchmark(config_override: dict = None):
    # Load config file
    config = load_config()
    if config_override:
        # Override config file values with CLI arguments if provided
        for section, params in config_override.items():
            if section in config:
                config[section].update({k: v for k, v in params.items() if v is not None})
            else:
                config[section] = {k: v for k, v in params.items() if v is not None}

    d_settings = config.get("dataset_settings", {})
    m_settings = config.get("model_settings", {})
    e_settings = config.get("evaluation_settings", {})

    active_dataset = d_settings.get("active_dataset", "custom_hard")
    custom_path = d_settings.get("custom_dataset_path", "data/custom_hard_benchmark.json")
    spider_path = d_settings.get("spider_dataset_path", "data/spider/dev.json")
    sample_size = d_settings.get("sample_size", 5)
    seed = d_settings.get("random_seed", 42)

    base_model_name = m_settings.get("base_model", "qwen2.5:1.5b")
    lora_path = ROOT_DIR / m_settings.get("lora_adapter_path", "models/adapters/lora_16bit")
    qlora_path = ROOT_DIR / m_settings.get("qlora_adapter_path", "models/adapters/qlora_4bit")

    use_gemini = e_settings.get("use_gemini_evaluator", True)
    output_file = ROOT_DIR / e_settings.get("output_results_path", "benchmark_results.json")

    eval_records = load_evaluation_dataset(active_dataset, custom_path, spider_path, sample_size, seed)

    if not eval_records:
        print("Error: No evaluation records loaded. Please check dataset path and settings.")
        return

    print(f"\n=== Starting NL2SQL Benchmark on Dataset Mode: '{active_dataset}' ({len(eval_records)} Test Cases) ===")
    
    # 1. Base Model Runner
    print(f"1. Initializing Base Model ({base_model_name})...")
    base_runner = OllamaBaseRunner(base_model_name)

    # 2. LoRA Runner
    lora_runner = None
    if lora_path.exists() and (lora_path / "adapter_config.json").exists():
        print(f"2. Initializing LoRA (16-bit) Model from {lora_path}...")
        try:
            lora_runner = LoRAModelRunner(lora_path)
        except Exception as e:
            print(f"Warning: Could not load LoRA model: {e}")

    # 3. QLoRA Runner
    qlora_runner = None
    if qlora_path.exists() and (qlora_path / "adapter_config.json").exists():
        print(f"3. Initializing QLoRA (4-bit) Model from {qlora_path}...")
        try:
            qlora_runner = LoRAModelRunner(qlora_path)
        except Exception as e:
            print(f"Warning: Could not load QLoRA model: {e}")

    # 4. Gemini Evaluator
    gemini_evaluator = None
    if use_gemini and os.getenv("GEMINI_API_KEY"):
        print("4. Initializing Gemini API Evaluator...")
        try:
            gemini_evaluator = GeminiEvaluator(model=e_settings.get("gemini_model", "gemini-2.5-flash"))
        except Exception as e:
            print(f"Warning: Gemini Evaluator initialization failed: {e}")

    results = []
    base_matches, lora_matches, qlora_matches = 0, 0, 0
    base_scores, lora_scores, qlora_scores = [], [], []

    for idx, item in enumerate(eval_records, 1):
        db_id = item["db_id"]
        question = item["question"]
        ref_sql = item["query"]
        difficulty = item.get("difficulty", "N/A")
        
        db_path = ROOT_DIR / "data" / "spider" / "database" / db_id / f"{db_id}.sqlite"
        if not db_path.exists():
            print(f"[{idx}/{len(eval_records)}] DB {db_id} not found at {db_path}, skipping...")
            continue

        schema = item.get("schema")
        if not schema and db_path.exists():
            schema = SQLiteEngine.extract_schema(db_path)
        elif not schema:
            schema = f"-- Table schema for {db_id}"
        ref_exec = SQLiteEngine.execute_query(db_path, ref_sql)
        ref_rows = ref_exec.get("rows", [])

        print(f"\n--- [{idx}/{len(eval_records)}] [Difficulty: {difficulty}] DB: {db_id} ---")
        print(f"Question: {question}")

        # Execute Base Model
        base_sql = base_runner.generate_sql(question, schema)
        base_exec_eval = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, base_sql)
        if base_exec_eval["match"]:
            base_matches += 1

        # Execute LoRA Model
        lora_sql = lora_runner.generate_sql(question, schema) if lora_runner else "-- Model not trained yet"
        lora_exec_eval = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, lora_sql) if lora_runner else {"match": False, "status": "NOT_AVAILABLE"}
        if lora_exec_eval["match"]:
            lora_matches += 1

        # Execute QLoRA Model
        qlora_sql = qlora_runner.generate_sql(question, schema) if qlora_runner else "-- Model not trained yet"
        qlora_exec_eval = ExecutionAccuracyEvaluator.evaluate(db_path, ref_sql, qlora_sql) if qlora_runner else {"match": False, "status": "NOT_AVAILABLE"}
        if qlora_exec_eval["match"]:
            qlora_matches += 1

        print(f"  [Base SLM SQL] : {base_sql} (Match: {base_exec_eval['match']} | Status: {base_exec_eval.get('status')})")
        print(f"  [LoRA SLM SQL] : {lora_sql} (Match: {lora_exec_eval['match']} | Status: {lora_exec_eval.get('status')})")

        # Gemini LLM Judge
        gemini_res = None
        if gemini_evaluator:
            gemini_res = gemini_evaluator.evaluate_all_three_models(
                question=question,
                schema=schema,
                ref_sql=ref_sql,
                ref_rows=ref_rows,
                base_eval={"sql": base_sql, "execution": base_exec_eval},
                lora_eval={"sql": lora_sql, "execution": lora_exec_eval},
                qlora_eval={"sql": qlora_sql, "execution": qlora_exec_eval}
            )
            base_scores.append(gemini_res["base_eval"].get("score", 0))
            lora_scores.append(gemini_res["lora_eval"].get("score", 0))
            qlora_scores.append(gemini_res["qlora_eval"].get("score", 0))

        results.append({
            "id": idx,
            "db_id": db_id,
            "question": question,
            "difficulty": difficulty,
            "ref_sql": ref_sql,
            "ref_execution_rows": ref_rows,
            "base_model": {
                "sql": base_sql,
                "execution_match": base_exec_eval["match"],
                "execution_status": base_exec_eval.get("status"),
                "execution_output": base_exec_eval.get("model_rows"),
                "execution_error": base_exec_eval.get("model_error"),
                "gemini_eval": gemini_res["base_eval"] if gemini_res else None
            },
            "lora_model": {
                "sql": lora_sql,
                "execution_match": lora_exec_eval["match"],
                "execution_status": lora_exec_eval.get("status"),
                "execution_output": lora_exec_eval.get("model_rows"),
                "execution_error": lora_exec_eval.get("model_error"),
                "gemini_eval": gemini_res["lora_eval"] if gemini_res else None
            },
            "qlora_model": {
                "sql": qlora_sql,
                "execution_match": qlora_exec_eval["match"],
                "execution_status": qlora_exec_eval.get("status"),
                "execution_output": qlora_exec_eval.get("model_rows"),
                "execution_error": qlora_exec_eval.get("model_error"),
                "gemini_eval": gemini_res["qlora_eval"] if gemini_res else None
            }
        })

    total = len(results)
    avg_base_score = sum(base_scores) / len(base_scores) if base_scores else 0
    avg_lora_score = sum(lora_scores) / len(lora_scores) if lora_scores else 0
    avg_qlora_score = sum(qlora_scores) / len(qlora_scores) if qlora_scores else 0

    print("\n" + "="*70)
    print("                      FINAL BENCHMARK SUMMARY")
    print("="*70)

    summary_table = [
        ["Model Variant", "Execution Accuracy", "Accuracy %", "Avg Gemini Score (0-10)"],
        [f"Base SLM ({base_model_name})", f"{base_matches}/{total}", f"{(base_matches/total)*100:.1f}%" if total else "0%", f"{avg_base_score:.2f}"],
        ["LoRA Model (16-bit)", f"{lora_matches}/{total}", f"{(lora_matches/total)*100:.1f}%" if total else "0%", f"{avg_lora_score:.2f}"],
        ["QLoRA Model (4-bit)", f"{qlora_matches}/{total}", f"{(qlora_matches/total)*100:.1f}%" if total else "0%", f"{avg_qlora_score:.2f}"]
    ]
    print(tabulate(summary_table, headers="firstrow", tablefmt="github"))

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed benchmark results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NL2SQL Benchmark on 3 Models")
    parser.add_argument("--dataset", type=str, choices=["custom_hard", "spider_dev", "combined"], help="Active dataset mode")
    parser.add_argument("--sample-size", type=int, help="Sample size for spider_dev mode")
    parser.add_argument("--seed", type=int, help="Random seed")
    args = parser.parse_args()

    cli_override = {}
    if args.dataset or args.sample_size or args.seed:
        cli_override["dataset_settings"] = {
            "active_dataset": args.dataset,
            "sample_size": args.sample_size,
            "random_seed": args.seed
        }

    run_benchmark(config_override=cli_override)
