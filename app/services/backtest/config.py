from __future__ import annotations

import hashlib
from typing import Literal, Optional, Sequence

from app.schemas.backtest import BacktestCostModel, BacktestStrategyConfig
from app.services.analyzer import ENGINE_VERSION
from app.services.context_hash import compute_context_hash

BACKTEST_ENGINE_VERSION = f"{ENGINE_VERSION}.backtest.1"


def compute_strategy_config_hash(config: BacktestStrategyConfig) -> str:
    """Compute a deterministic SHA-256 hash over the canonical strategy config JSON."""
    payload = config.model_dump(mode="json")
    if config.critic_haircut_ablation_mode == "off":
        payload.pop("critic_haircut_ablation_mode", None)
        payload.pop("critic_soft_penalty_score_max", None)
        payload.pop("critic_soft_penalty_amount", None)
    return compute_context_hash(payload)


def build_scope_key(
    mode: Literal["single_ticker", "portfolio"],
    *,
    ticker: Optional[str] = None,
    tickers: Optional[Sequence[str]] = None,
) -> str:
    """Build the canonical cache scope key (max 64 chars) for a backtest run."""
    if mode == "single_ticker":
        if not ticker:
            raise ValueError("ticker is required when mode is 'single_ticker'.")
        return f"TICKER:{ticker.strip().upper()}"
    if tickers:
        normalized = sorted({item.strip().upper() for item in tickers if item.strip()})
        digest = hashlib.sha256(",".join(normalized).encode("utf-8")).hexdigest()[:16]
        return f"PORTFOLIO:{digest}"
    return "PORTFOLIO"


__all__ = [
    "BACKTEST_ENGINE_VERSION",
    "BacktestCostModel",
    "BacktestStrategyConfig",
    "build_scope_key",
    "compute_strategy_config_hash",
]
