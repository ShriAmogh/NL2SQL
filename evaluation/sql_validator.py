import re
from typing import Dict, Any, Tuple
import sqlglot

FORBIDDEN_KEYWORDS = [
    r"\bINSERT\b", r"\bUPDATE\b", r"\bDELETE\b", r"\bDROP\b",
    r"\bALTER\b", r"\bTRUNCATE\b", r"\bCREATE\b", r"\bGRANT\b", r"\bREVOKE\b"
]

class SQLValidator:
    """Validates SQL query syntax, structure, and read-only safety constraints."""

    @staticmethod
    def validate_safety(sql: str) -> Tuple[bool, str]:
        """Ensures query contains only read-only statements."""
        sql_upper = sql.upper()
        for kw in FORBIDDEN_KEYWORDS:
            if re.search(kw, sql_upper):
                return False, f"Forbidden keyword detected: {kw}"
        return True, "Query passed safety check."

    @staticmethod
    def validate_syntax(sql: str, dialect: str = "sqlite") -> Dict[str, Any]:
        """Validates query syntax using sqlglot."""
        is_safe, safety_msg = SQLValidator.validate_safety(sql)
        if not is_safe:
            return {"valid": False, "error": safety_msg}

        try:
            parsed = sqlglot.parse_one(sql, read=dialect)
            if parsed is None:
                return {"valid": False, "error": "Failed to parse SQL statement."}
            return {"valid": True, "error": None, "parsed_ast": str(parsed)}
        except Exception as e:
            return {"valid": False, "error": f"SQL syntax error: {str(e)}"}

    @staticmethod
    def extract_sql_from_text(text: str) -> str:
        """Extracts SQL string from markdown code blocks or raw text."""
        if not text:
            return ""
        
        # Look for ```sql ... ```
        match = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
            
        # Look for ``` ... ```
        match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
            
        # Strip trailing semicolon / whitespace if plain text
        cleaned = text.strip()
        if "SELECT" in cleaned.upper() or "WITH" in cleaned.upper():
            # Find starting index of SELECT or WITH
            idx = max(cleaned.upper().find("SELECT"), cleaned.upper().find("WITH"))
            if idx != -1:
                cleaned = cleaned[idx:]
        return cleaned
