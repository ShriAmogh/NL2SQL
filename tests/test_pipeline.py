import pytest
from pathlib import Path
from database.sqlite_engine import SQLiteEngine
from evaluation.sql_validator import SQLValidator
from evaluation.execution_accuracy import ExecutionAccuracyEvaluator
from evaluation.gemini_evaluator import GeminiEvaluator

def test_sql_validator_safety():
    is_safe, msg = SQLValidator.validate_safety("SELECT * FROM users;")
    assert is_safe is True
    
    is_safe, msg = SQLValidator.validate_safety("DROP TABLE users;")
    assert is_safe is False
    assert "DROP" in msg

def test_sqlite_engine_and_execution_accuracy(tmp_path):
    db_file = tmp_path / "test.sqlite"
    conn = SQLiteEngine.get_connection(db_file, read_only=False)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE users (id INT PRIMARY KEY, name TEXT);")
    cursor.execute("INSERT INTO users VALUES (1, 'Alice'), (2, 'Bob');")
    conn.commit()
    conn.close()

    schema = SQLiteEngine.extract_schema(db_file)
    assert "CREATE TABLE users" in schema

    ref_sql = "SELECT name FROM users WHERE id = 1;"
    model_sql = "SELECT name FROM users WHERE id = 1;"
    
    eval_res = ExecutionAccuracyEvaluator.evaluate(db_file, ref_sql, model_sql)
    assert eval_res["match"] is True
    assert eval_res["exact_sql_match"] is True

def test_gemini_evaluator_initialization():
    evaluator = GeminiEvaluator()
    assert evaluator.api_key is not None
