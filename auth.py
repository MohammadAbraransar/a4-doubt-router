"""SQLite-backed user authentication and per-user triage history for A4."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List

ROOT = Path(__file__).resolve().parent
DEFAULT_AUTH_DB = ROOT / "data" / "users.db"
EMAIL_REGEX = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$")
PBKDF2_ITERATIONS = 120_000


def get_auth_db_path() -> Path:
    return Path(os.getenv("A4_AUTH_DB", str(DEFAULT_AUTH_DB)))


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    db_path = get_auth_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_auth_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                threshold REAL NOT NULL DEFAULT 0.55,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS triage_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                topic TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )


def _hash_password(password: str, salt_hex: str) -> str:
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return derived.hex()


def register_user(name: str, email: str, password: str) -> Dict[str, Any]:
    """Create a new user account with salted PBKDF2-SHA256 password hashing."""
    init_auth_db()
    clean_name = (name or "").strip()
    clean_email = (email or "").strip().lower()
    if len(clean_name) < 2:
        raise ValueError("Full name must be at least 2 characters.")
    if not EMAIL_REGEX.match(clean_email):
        raise ValueError("Enter a valid email address.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    salt_hex = os.urandom(16).hex()
    pwd_hash = _hash_password(password, salt_hex)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with _connect() as conn:
        try:
            cur = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, salt, threshold, created_at)
                VALUES (?, ?, ?, ?, 0.55, ?)
                """,
                (clean_name, clean_email, pwd_hash, salt_hex, created_at),
            )
            user_id = cur.lastrowid
        except sqlite3.IntegrityError as exc:
            raise ValueError("An account with this email already exists.") from exc

    return {
        "id": user_id,
        "name": clean_name,
        "email": clean_email,
        "threshold": 0.55,
        "created_at": created_at,
    }


def authenticate_user(email: str, password: str) -> Dict[str, Any]:
    """Verify email and password; returns user dict or raises ValueError."""
    init_auth_db()
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        raise ValueError("Email and password are required.")

    with _connect() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, salt, threshold, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()

    if row is None:
        raise ValueError("Invalid email or password.")

    candidate_hash = _hash_password(password, row["salt"])
    if not hmac.compare_digest(candidate_hash, row["password_hash"]):
        raise ValueError("Invalid email or password.")

    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "threshold": float(row["threshold"]),
        "created_at": row["created_at"],
    }


def save_user_threshold(user_id: int, threshold: float) -> None:
    init_auth_db()
    with _connect() as conn:
        conn.execute("UPDATE users SET threshold = ? WHERE id = ?", (float(threshold), user_id))


def add_user_history(
    user_id: int, question: str, topic: str, confidence: float, status: str
) -> None:
    init_auth_db()
    now = datetime.now().strftime("%H:%M:%S")
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO triage_history (user_id, question, topic, confidence, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, question, topic, float(confidence), status, now),
        )


def get_user_history(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
    init_auth_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT created_at AS time, question, topic, confidence, status
            FROM triage_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [
        {
            "time": r["time"],
            "question": r["question"],
            "topic": r["topic"],
            "confidence": f"{float(r['confidence']):.1%}",
            "status": r["status"],
        }
        for r in rows
    ]


def clear_user_history(user_id: int) -> None:
    init_auth_db()
    with _connect() as conn:
        conn.execute("DELETE FROM triage_history WHERE user_id = ?", (user_id,))
