# Token usage extractor, USD cost calculator, & spend-cap circuit breaker

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from fastapi import HTTPException
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    daily_spend_cap_usd: float = 5.00
    per_request_cap_usd: float = 0.05
    qa_pass_threshold: float = 0.85
    max_retries: int = 2
    db_path: str = "logs/cost_governance.db"
    jsonl_log_path: str = "logs/token_audit.jsonl"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

# Gemini API pricing per 1M tokens (USD, Dec 2026)
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
}


class CostGovernanceLedger:
    def __init__(
        self, db_path: str | None = None, jsonl_path: str | None = None
    ):
        self.db_path = db_path or settings.db_path
        self.jsonl_path = jsonl_path or settings.jsonl_log_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.jsonl_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS token_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    node TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL
                )
                """)

    def calculate_cost_usd(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        rates = MODEL_PRICING_PER_1M.get(
            model, {"input": 0.50, "output": 3.00}
        )
        cost = (input_tokens / 1_000_000) * rates["input"] + (
            output_tokens / 1_000_000
        ) * rates["output"]
        return round(cost, 6)

    def get_today_spend_usd(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM token_usage_log "
                "WHERE timestamp_utc LIKE ?",
                (f"{today_prefix}%",),
            ).fetchone()
        return round(float(row[0]), 6)

    def enforce_budget_guardrail(
        self, request_spend_so_far: float = 0.0
    ) -> float:
        daily_spent = self.get_today_spend_usd()
        if daily_spent >= settings.daily_spend_cap_usd:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Daily spend cap reached (${daily_spent:.4f} / "
                    f"${settings.daily_spend_cap_usd:.2f} USD). Inference "
                    "halted."
                ),
            )
        if request_spend_so_far >= settings.per_request_cap_usd:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Per-request spend ceiling reached "
                    f"(${request_spend_so_far:.4f} / "
                    f"${settings.per_request_cap_usd:.4f} USD). Retry loop "
                    "halted."
                ),
            )
        return round(settings.daily_spend_cap_usd - daily_spent, 6)

    def record_call(
        self,
        request_id: str,
        attempt: int,
        node: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        cost_usd = self.calculate_cost_usd(model, input_tokens, output_tokens)
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO token_usage_log
                (timestamp_utc, request_id, attempt, node, model,
                 input_tokens, output_tokens, cost_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    request_id,
                    attempt,
                    node,
                    model,
                    input_tokens,
                    output_tokens,
                    cost_usd,
                ),
            )
        entry = {
            "timestamp_utc": ts,
            "request_id": request_id,
            "attempt": attempt,
            "node": node,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return cost_usd
