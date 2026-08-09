import ollama
from typing import Dict, Any
from evaluation.sql_validator import SQLValidator

class OllamaBaseRunner:
    """Base SLM Runner using local Ollama model (e.g. qwen2.5:1.5b)."""

    def __init__(self, model_name: str = "qwen2.5:1.5b"):
        self.model_name = model_name

    def generate_sql(self, question: str, schema: str) -> str:
        """Generates SQL query from question and schema using Base SLM."""
        prompt = f"""You are a SQLite expert. Given the database schema below, write ONLY a valid SQLite SQL query that answers the question. Do not include markdown or explanations.

Database Schema:
{schema}

Question: {question}

SQL Query:"""

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            raw_output = response["message"]["content"]
            sql = SQLValidator.extract_sql_from_text(raw_output)
            return sql
        except Exception as e:
            return f"-- Error generating query: {str(e)}"
