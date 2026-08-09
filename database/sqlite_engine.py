import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Tuple

class SQLiteEngine:
    """Read-only engine for executing SQL queries and inspecting schemas in SQLite databases."""

    @staticmethod
    def get_connection(db_path: str | Path, read_only: bool = True) -> sqlite3.Connection:
        """Returns an SQLite connection."""
        abs_path = Path(db_path).resolve()
        if read_only:
            if not abs_path.exists():
                raise FileNotFoundError(f"SQLite database file not found: {abs_path}")
            uri_path = f"file:{abs_path}?mode=ro"
            return sqlite3.connect(uri_path, uri=True, timeout=5.0)
        else:
            return sqlite3.connect(str(abs_path), timeout=5.0)

    @staticmethod
    def extract_schema(db_path: str | Path) -> str:
        """
        Extracts CREATE TABLE schema statements for all tables in the SQLite database.
        Returns a formatted schema string suitable for LLM prompts.
        """
        conn = SQLiteEngine.get_connection(db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = cursor.fetchall()
        
        schema_parts = []
        for table_name, create_sql in tables:
            if create_sql:
                # Clean double quotes from schema statements
                clean_sql = create_sql.replace('"', '').strip()
                schema_parts.append(clean_sql + ";")
            else:
                # Fallback if sql is None (e.g. virtual tables)
                cursor.execute(f"PRAGMA table_info('{table_name}');")
                cols = cursor.fetchall()
                col_defs = [f"{c[1]} {c[2]}" for c in cols]
                schema_parts.append(f"CREATE TABLE {table_name} ({', '.join(col_defs)});")
                
        conn.close()
        return "\n\n".join(schema_parts)

    @staticmethod
    def execute_query(db_path: str | Path, query: str, max_rows: int = 100) -> Dict[str, Any]:
        """
        Executes a read-only SQL query against the specified SQLite database file.
        """
        try:
            conn = SQLiteEngine.get_connection(db_path)
            cursor = conn.cursor()
            
            cursor.execute(query)
            
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(max_rows)
            conn.close()
            
            return {
                "success": True,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "error": None
            }
        except Exception as e:
            return {
                "success": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": str(e)
            }
