"""Küçük anahtar-değer JSON deposu (app_state tablosu): son rapor, son backtest özeti vb."""
import json
import math
from datetime import datetime

from db import get_db_connection


def sanitize_json(obj):
    """PostgreSQL JSONB NaN/Infinity kabul etmez: bunları None'a çevirir (dict/list içinde özyinelemeli)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def save_state(key: str, payload: dict) -> None:
    body = json.dumps(sanitize_json(payload), ensure_ascii=False, default=str, allow_nan=False)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO app_state (state_key, payload, updated_at)
                VALUES (%s, %s::jsonb, CURRENT_TIMESTAMP)
                ON CONFLICT (state_key)
                DO UPDATE SET payload = EXCLUDED.payload, updated_at = CURRENT_TIMESTAMP;
                """,
                (key, body),
            )
        conn.commit()


def load_state(key: str) -> tuple[dict, datetime | None] | None:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT payload, updated_at FROM app_state WHERE state_key = %s;", (key,))
            row = cur.fetchone()
    if not row:
        return None
    return row[0], row[1]
