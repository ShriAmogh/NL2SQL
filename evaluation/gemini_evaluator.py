import os
import json
import httpx
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

class GeminiEvaluator:
    """Evaluates generated SQL against Reference SQL and dataset ground truth using Gemini API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set in environment or .env file.")
        self.model = model

    def evaluate_model_output(
        self,
        question: str,
        schema: str,
        ref_sql: str,
        ref_rows: list,
        model_name: str,
        generated_sql: str,
        execution_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Uses Gemini to evaluate a single model's generated SQL against the reference SQL & execution results.
        Returns a JSON dictionary containing score (0-10), correctness boolean, and evaluation reasoning.
        """
        prompt = f"""You are an expert SQL evaluator. Your task is to evaluate the correctness of a model-generated SQLite SQL query compared to a reference SQL query for a natural language question and database schema.

Question: {question}

Database Schema:
{schema}

Reference SQL:
{ref_sql}

Reference Execution Sample (first 5 rows):
{json.dumps(ref_rows[:5])}

Model Being Evaluated: {model_name}
Model Generated SQL:
{generated_sql}

Model Execution Output:
{json.dumps(execution_result)}

Instructions:
1. Compare the Model Generated SQL with the Reference SQL and execution results.
2. Determine if the Model Generated SQL is correct and answers the user's question accurately.
3. Output ONLY a valid JSON object matching this schema:
{{
  "score": <number from 0 to 10>,
  "is_correct": <boolean true/false>,
  "evaluation_summary": "<brief explanation of why the query is correct or incorrect>"
}}
Do NOT output markdown code blocks or extra text outside the JSON object.
"""
        try:
            import time
            max_retries = 5
            text_content = None

            for attempt in range(max_retries):
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
                    headers = {"Content-Type": "application/json"}
                    payload = {
                        "contents": [{"parts": [{"text": prompt}]}]
                    }
                    with httpx.Client(timeout=30.0) as http_client:
                        resp = http_client.post(url, json=payload, headers=headers)
                        resp.raise_for_status()
                        data = resp.json()
                        text_content = data["candidates"][0]["content"]["parts"][0]["text"]
                        break
                except Exception as err:
                    is_429 = "429" in str(err) or "RESOURCE_EXHAUSTED" in str(err) or "Quota" in str(err) or "quota" in str(err)
                    if is_429 and attempt < max_retries - 1:
                        print(f"  [Gemini API Rate Limit] 429 Resource Exhausted. Sleeping 12s (Attempt {attempt+1}/{max_retries})...")
                        time.sleep(12.0)
                        continue
                    if attempt == max_retries - 1:
                        raise err
                    time.sleep(2.0)

            if not text_content:
                raise RuntimeError("Failed to obtain response from Gemini API after retries.")

            cleaned_text = text_content.strip()
            if cleaned_text.startswith("```json"):
                cleaned_text = cleaned_text[7:]
            if cleaned_text.startswith("```"):
                cleaned_text = cleaned_text[3:]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            
            result = json.loads(cleaned_text.strip())
            return {
                "model_name": model_name,
                "score": float(result.get("score", 0)),
                "is_correct": bool(result.get("is_correct", False)),
                "evaluation_summary": result.get("evaluation_summary", ""),
                "raw_response": text_content
            }
        except Exception as e:
            return {
                "model_name": model_name,
                "score": 0.0,
                "is_correct": False,
                "evaluation_summary": f"Gemini evaluation error: {str(e)}",
                "raw_response": None
            }

    def evaluate_all_three_models(
        self,
        question: str,
        schema: str,
        ref_sql: str,
        ref_rows: list,
        base_eval: Dict[str, Any],
        lora_eval: Dict[str, Any],
        qlora_eval: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluates all three models (Base, LoRA, QLoRA) outputs together against the dataset ground truth."""
        import time

        base_res = self.evaluate_model_output(
            question, schema, ref_sql, ref_rows, "Base Model (qwen2.5:1.5b)", 
            base_eval.get("sql", ""), base_eval.get("execution", {})
        )
        time.sleep(1.0)

        lora_res = self.evaluate_model_output(
            question, schema, ref_sql, ref_rows, "LoRA Model (16-bit)", 
            lora_eval.get("sql", ""), lora_eval.get("execution", {})
        )
        time.sleep(1.0)

        qlora_res = self.evaluate_model_output(
            question, schema, ref_sql, ref_rows, "QLoRA Model (4-bit)", 
            qlora_eval.get("sql", ""), qlora_eval.get("execution", {})
        )

        return {
            "question": question,
            "ref_sql": ref_sql,
            "base_eval": base_res,
            "lora_eval": lora_res,
            "qlora_eval": qlora_res
        }
