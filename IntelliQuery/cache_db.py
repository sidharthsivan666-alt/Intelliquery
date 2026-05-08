"""
==========================================================================
IntelliQuery - Response Cache & Feedback Database Module
==========================================================================

Provides SQLite-backed:
  1. Response Caching  — avoid re-querying the LLM for repeated questions.
  2. User Feedback     — thumbs-up / thumbs-down ratings per response.
  3. Query Audit Log   — every query is logged with latency & token stats.

Database location:  data/intelliquery.db  (auto-created)

==========================================================================
"""

import sqlite3
import hashlib
import os
from typing import Optional, Dict


# Database lives alongside the FAISS index inside the data/ folder.
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "intelliquery.db")


# =========================================================================
# CONNECTION HELPER
# =========================================================================
def _get_connection() -> sqlite3.Connection:
    """Return a SQLite connection, creating the data directory if needed."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


# =========================================================================
# SCHEMA INITIALISATION
# =========================================================================
def init_db() -> None:
    """Create tables if they do not already exist."""
    conn = _get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS response_cache (
            cache_key      TEXT PRIMARY KEY,
            question       TEXT NOT NULL,
            answer         TEXT NOT NULL,
            model          TEXT,
            temperature    REAL,
            top_k          INTEGER,
            prompt_tokens  INTEGER DEFAULT 0,
            answer_tokens  INTEGER DEFAULT 0,
            created_at     TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            question   TEXT NOT NULL,
            answer     TEXT NOT NULL,
            rating     INTEGER NOT NULL,   -- 1 = thumbs up, -1 = thumbs down
            model      TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS query_log (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            question       TEXT NOT NULL,
            answer         TEXT NOT NULL,
            model          TEXT,
            temperature    REAL,
            top_k          INTEGER,
            prompt_tokens  INTEGER DEFAULT 0,
            answer_tokens  INTEGER DEFAULT 0,
            cached         INTEGER DEFAULT 0,
            latency_ms     REAL DEFAULT 0,
            created_at     TEXT DEFAULT (datetime('now'))
        );
    """)
    conn.commit()
    conn.close()


# =========================================================================
# CACHE KEY GENERATION
# =========================================================================
def _cache_key(
    question: str, model: str, temperature: float, top_k: int
) -> str:
    """Deterministic SHA-256 hash used as the cache lookup key."""
    raw = f"{question.strip().lower()}|{model}|{temperature}|{top_k}"
    return hashlib.sha256(raw.encode()).hexdigest()


# =========================================================================
# RESPONSE CACHE — READ
# =========================================================================
def get_cached_response(
    question: str, model: str, temperature: float, top_k: int
) -> Optional[Dict]:
    """
    Look up a cached answer for the given query parameters.

    Returns:
        Dict with keys (answer, prompt_tokens, answer_tokens) or None.
    """
    init_db()
    conn = _get_connection()
    key = _cache_key(question, model, temperature, top_k)
    row = conn.execute(
        "SELECT answer, prompt_tokens, answer_tokens "
        "FROM response_cache WHERE cache_key = ?",
        (key,),
    ).fetchone()
    conn.close()
    if row:
        return {"answer": row[0], "prompt_tokens": row[1], "answer_tokens": row[2]}
    return None


# =========================================================================
# RESPONSE CACHE — WRITE
# =========================================================================
def store_cached_response(
    question: str,
    answer: str,
    model: str,
    temperature: float,
    top_k: int,
    prompt_tokens: int = 0,
    answer_tokens: int = 0,
) -> None:
    """Insert or replace a cached response."""
    init_db()
    conn = _get_connection()
    key = _cache_key(question, model, temperature, top_k)
    conn.execute(
        """INSERT OR REPLACE INTO response_cache
           (cache_key, question, answer, model, temperature, top_k,
            prompt_tokens, answer_tokens)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (key, question, answer, model, temperature, top_k,
         prompt_tokens, answer_tokens),
    )
    conn.commit()
    conn.close()


# =========================================================================
# USER FEEDBACK — WRITE
# =========================================================================
def store_feedback(
    question: str, answer: str, rating: int, model: str = ""
) -> None:
    """Store user feedback. rating: 1 = thumbs-up, -1 = thumbs-down."""
    init_db()
    conn = _get_connection()
    conn.execute(
        "INSERT INTO feedback (question, answer, rating, model) "
        "VALUES (?, ?, ?, ?)",
        (question, answer, rating, model),
    )
    conn.commit()
    conn.close()


# =========================================================================
# USER FEEDBACK — STATS
# =========================================================================
def get_feedback_stats() -> Dict[str, int]:
    """Return aggregate feedback counts."""
    init_db()
    conn = _get_connection()
    up = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE rating = 1"
    ).fetchone()[0]
    down = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE rating = -1"
    ).fetchone()[0]
    conn.close()
    return {"thumbs_up": up, "thumbs_down": down, "total": up + down}


# =========================================================================
# QUERY AUDIT LOG
# =========================================================================
def log_query(
    question: str,
    answer: str,
    model: str,
    temperature: float,
    top_k: int,
    prompt_tokens: int,
    answer_tokens: int,
    cached: bool,
    latency_ms: float,
) -> None:
    """Log every query for audit / analytics."""
    init_db()
    conn = _get_connection()
    conn.execute(
        """INSERT INTO query_log
           (question, answer, model, temperature, top_k,
            prompt_tokens, answer_tokens, cached, latency_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (question, answer, model, temperature, top_k,
         prompt_tokens, answer_tokens, int(cached), latency_ms),
    )
    conn.commit()
    conn.close()


# =========================================================================
# CACHE MANAGEMENT
# =========================================================================
def clear_cache() -> None:
    """Delete all cached responses."""
    init_db()
    conn = _get_connection()
    conn.execute("DELETE FROM response_cache")
    conn.commit()
    conn.close()


def get_cache_count() -> int:
    """Return the number of cached responses."""
    init_db()
    conn = _get_connection()
    count = conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]
    conn.close()
    return count
