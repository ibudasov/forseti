from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field
from app.schemas.analyze import DecisionDiagnosis


class ScreeningItem(BaseModel):
    ticker: str
    sector_tag: str
    status: Literal["ok", "error"]
    decision: Optional[Literal["trade", "watchlist", "no_trade"]] = None
    entry_range: Optional[Tuple[float, float]] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[Tuple[float, float]] = None
    risk_reward: Optional[float] = None
    position_size_eur: Optional[float] = None
    shares: Optional[int] = None
    position_size_usd: Optional[float] = None
    fx_usd_per_eur: Optional[float] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    checklist_score: Optional[int] = None
    debug_reason: Optional[str] = None
    diagnosis: Optional[DecisionDiagnosis] = None
    reasons: Optional[list[str]] = None
    time_stop_at: Optional[date] = None
    ranking_score: Optional[float] = Field(default=None, ge=0, le=1)
    cross_sectional_rank: Optional[int] = Field(default=None, ge=1)


class ScreeningResponse(BaseModel):
    generated_at: datetime
    engine_version: str
    universe_size: int
    analyzed_count: int
    failed_count: int
    trade_count: int
    watchlist_count: int
    no_trade_count: int
    items: list[ScreeningItem]
    summary: Optional[dict[str, int]] = None
    fx_usd_per_eur: Optional[float] = None
    account_size_eur: Optional[float] = None

    model_config = ConfigDict(extra="allow")
