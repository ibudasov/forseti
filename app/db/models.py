from __future__ import annotations

import enum
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Column, Field, SQLModel


class SectorTag(str, enum.Enum):
    ai = "ai"
    defence = "defence"
    nuclear = "nuclear"
    green_energy = "green_energy"
    quantum = "quantum"
    robotics = "robotics"
    space = "space"
    neocloud = "neocloud"
    healthcare = "healthcare"
    financials = "financials"
    industrials = "industrials"
    energy = "energy"
    consumer_staples = "consumer_staples"


class Decision(str, enum.Enum):
    trade = "trade"
    watchlist = "watchlist"
    no_trade = "no_trade"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Security(SQLModel, table=True):
    __tablename__ = "security"

    id: Optional[int] = Field(default=None, primary_key=True)
    ticker: str = Field(
        sa_column=Column(sa.String(length=16), nullable=False, unique=True, index=True)
    )
    name: str = Field(sa_column=Column(sa.String(length=255), nullable=False))
    exchange: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    sector_tag: SectorTag = Field(
        sa_column=Column(
            sa.String(length=32),
            sa.CheckConstraint(
                "sector_tag IN ("
                "'ai','defence','nuclear','green_energy','quantum','robotics','space','neocloud',"
                "'healthcare','financials','industrials','energy','consumer_staples'"
                ")",
                name="ck_security_sector_tag",
            ),
            nullable=False,
        )
    )
    currency: str = Field(
        default="USD", sa_column=Column(sa.String(length=8), nullable=False)
    )
    is_active: bool = Field(
        default=True,
        sa_column=Column(sa.Boolean(), nullable=False, server_default=sa.text("TRUE")),
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )


class PriceBar(SQLModel, table=True):
    __tablename__ = "price_bar"
    __table_args__ = (
        sa.Index("ix_price_bar_security_date_desc", "security_id", sa.desc("bar_date")),
    )

    security_id: int = Field(foreign_key="security.id", primary_key=True)
    bar_date: date = Field(sa_column=Column(sa.Date, primary_key=True, nullable=False))
    open: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    high: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    low: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    close: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    volume: int = Field(sa_column=Column(sa.BigInteger, nullable=False))


class Fundamental(SQLModel, table=True):
    __tablename__ = "fundamental"

    id: Optional[int] = Field(default=None, primary_key=True)
    security_id: int = Field(foreign_key="security.id", nullable=False)
    as_of_date: date = Field(sa_column=Column(sa.Date, nullable=False))
    revenue_growth: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(12, 6), nullable=True))
    fcf: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(18, 4), nullable=True))
    debt_to_equity: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(12, 6), nullable=True))
    eps_trend: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(12, 6), nullable=True))
    margins: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(12, 6), nullable=True))
    raw_payload: Dict[str, Any] = Field(sa_column=Column(JSONB, nullable=False))
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )


class FundamentalObservation(SQLModel, table=True):
    __tablename__ = "fundamental_observation"
    __table_args__ = (
        sa.Index("ix_fundamental_observation_metric_period", "security_id", "metric_name", "period_end"),
        sa.Index(
            "ix_fundamental_observation_metric_fiscal_period",
            "security_id",
            "metric_name",
            "fiscal_period",
            "period_end",
        ),
        sa.UniqueConstraint(
            "security_id",
            "metric_name",
            "period_start",
            "period_end",
            "fiscal_period",
            "form_type",
            "unit",
            "source_concept",
            "accession_number",
            "is_derived",
            name="uq_fundamental_observation_ingest",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    security_id: int = Field(foreign_key="security.id", nullable=False)
    metric_name: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    value: Decimal = Field(sa_column=Column(sa.Numeric(24, 6), nullable=False))
    unit: Optional[str] = Field(default=None, sa_column=Column(sa.String(length=32), nullable=True))
    period_start: date = Field(sa_column=Column(sa.Date, nullable=False))
    period_end: date = Field(sa_column=Column(sa.Date, nullable=False))
    fiscal_year: Optional[int] = Field(default=None, sa_column=Column(sa.Integer, nullable=True))
    fiscal_period: str = Field(sa_column=Column(sa.String(length=4), nullable=False))
    form_type: str = Field(sa_column=Column(sa.String(length=8), nullable=False))
    filed_at: Optional[date] = Field(default=None, sa_column=Column(sa.Date, nullable=True))
    accession_number: Optional[str] = Field(default=None, sa_column=Column(sa.String(length=32), nullable=True))
    source_concept: str = Field(sa_column=Column(sa.String(length=128), nullable=False))
    source_url: str = Field(sa_column=Column(sa.Text, nullable=False))
    is_derived: bool = Field(
        default=False,
        sa_column=Column(sa.Boolean(), nullable=False, server_default=sa.text("FALSE")),
    )
    derivation: Optional[str] = Field(default=None, sa_column=Column(sa.Text, nullable=True))
    ingested_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )


class EarningsEvent(SQLModel, table=True):
    __tablename__ = "earnings_event"

    security_id: int = Field(foreign_key="security.id", primary_key=True)
    report_date: date = Field(sa_column=Column(sa.Date, primary_key=True, nullable=False))
    confirmed: bool = Field(
        default=False,
        sa_column=Column(sa.Boolean(), nullable=False, server_default=sa.text("FALSE")),
    )


class MacroDaily(SQLModel, table=True):
    __tablename__ = "macro_daily"

    obs_date: date = Field(sa_column=Column(sa.Date, primary_key=True, nullable=False))
    vix: Optional[Decimal] = Field(default=None, sa_column=Column(sa.Numeric(8, 3), nullable=True))
    eur_usd: Optional[Decimal] = Field(default=None, sa_column=Column(sa.Numeric(10, 6), nullable=True))


class TechnicalFeature(SQLModel, table=True):
    __tablename__ = "technical_feature"

    security_id: int = Field(foreign_key="security.id", primary_key=True)
    as_of_date: date = Field(sa_column=Column(sa.Date, primary_key=True, nullable=False))
    rsi_14: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(7, 4), nullable=True))
    sma_50: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    sma_200: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    volume_trend: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 6), nullable=True))


class SourceType(str, enum.Enum):
    filing_business = "filing_business"
    filing_risk = "filing_risk"
    filing_mda = "filing_mda"
    analyst_recommendations = "analyst_recommendations"
    earnings_calendar = "earnings_calendar"
    earnings_release = "earnings_release"
    earnings_call_transcript = "earnings_call_transcript"
    company_news = "company_news"
    sector_news = "sector_news"


class SourceQualityTier(str, enum.Enum):
    primary_regulatory = "primary_regulatory"
    primary_company = "primary_company"
    secondary_reputable = "secondary_reputable"
    unknown = "unknown"


class DocumentChunk(SQLModel, table=True):
    __tablename__ = "document_chunk"
    __table_args__ = (
        sa.Index("ix_document_chunk_ticker_source_type", "ticker", "source_type"),
        sa.Index("ix_document_chunk_published_at", "published_at"),
        sa.Index(
            "ix_document_chunk_ticker_quality_published",
            "ticker",
            "source_quality_tier",
            "published_at",
        ),
        sa.UniqueConstraint("source_hash", name="uq_document_chunk_source_hash"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    ticker: str = Field(sa_column=Column(sa.String(length=16), nullable=False, index=True))
    source_type: SourceType = Field(
        sa_column=Column(
            sa.String(length=32),
            nullable=False,
        )
    )
    document_id: str = Field(sa_column=Column(sa.String(length=128), nullable=False, index=True))
    source_url: str = Field(sa_column=Column(sa.Text, nullable=False))
    publisher: str = Field(sa_column=Column(sa.String(length=255), nullable=False))
    title: str = Field(sa_column=Column(sa.String(length=512), nullable=False))
    form_type: Optional[str] = Field(default=None, sa_column=Column(sa.String(length=16), nullable=True))
    accession_number: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=32), nullable=True),
    )
    period_start: Optional[date] = Field(default=None, sa_column=Column(sa.Date, nullable=True))
    period_end: Optional[date] = Field(default=None, sa_column=Column(sa.Date, nullable=True))
    source_quality_tier: SourceQualityTier = Field(
        sa_column=Column(sa.String(length=32), nullable=False),
    )
    source_hash: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    published_at: Optional[datetime] = Field(
        sa_column=Column(sa.DateTime(timezone=True), nullable=True)
    )
    ingested_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )
    chunk_index: int = Field(sa_column=Column(sa.Integer, nullable=False))
    text: str = Field(sa_column=Column(sa.Text, nullable=False))
    embedding: Optional[List[float]] = Field(
        default=None,
        sa_column=Column(Vector(768), nullable=True),
    )


class Recommendation(SQLModel, table=True):
    __tablename__ = "recommendation"
    __table_args__ = (
        sa.Index("ix_recommendation_created_at", "created_at"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    security_id: int = Field(foreign_key="security.id", nullable=False)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )
    decision: Decision = Field(
        sa_column=Column(
            sa.String(length=16),
            sa.CheckConstraint(
                "decision IN ('trade','watchlist','no_trade')",
            ),
            nullable=False,
        )
    )
    entry_low: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    entry_high: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    stop_loss: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    take_profit_1: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    take_profit_2: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    risk_reward: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(10, 4), nullable=True))
    position_size: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(14, 4), nullable=True))
    confidence: Optional[Decimal] = Field(sa_column=Column(sa.Numeric(4, 3), nullable=True))
    reasons: List[str] = Field(sa_column=Column(JSONB, nullable=False), default_factory=list)
    warnings: List[str] = Field(sa_column=Column(JSONB, nullable=False), default_factory=list)
    full_payload: Dict[str, Any] = Field(sa_column=Column(JSONB, nullable=False))
    engine_version: str = Field(sa_column=Column(sa.String(length=64), nullable=False))


class AgentRun(SQLModel, table=True):
    __tablename__ = "agent_runs"
    __table_args__ = (sa.Index("ix_agent_runs_ticker_as_of_date", "ticker", "as_of_date"),)

    run_id: str = Field(sa_column=Column(sa.String(length=36), primary_key=True))
    trace_id: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=32), nullable=True),
    )
    session_id: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=128), nullable=True, index=True),
    )
    caller_channel: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=64), nullable=True, index=True),
    )
    actor_ref: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=128), nullable=True, index=True),
    )
    ticker: str = Field(sa_column=Column(sa.String(length=16), nullable=False, index=True))
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )
    as_of_date: Optional[date] = Field(default=None, sa_column=Column(sa.Date(), nullable=True))
    as_of_date_source: Optional[str] = Field(
        default=None, sa_column=Column(sa.String(length=32), nullable=True)
    )
    final_decision: Optional[Decision] = Field(
        default=None, sa_column=Column(sa.String(length=16), nullable=True)
    )
    total_latency_ms: float = Field(default=0.0, nullable=False)
    token_usage: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSONB, nullable=False))
    warnings: List[str] = Field(default_factory=list, sa_column=Column(JSONB, nullable=False))
    entered_agent_layer: bool = Field(
        default=False,
        sa_column=Column(sa.Boolean(), nullable=False, server_default=sa.text("FALSE")),
    )
    adk_event_count: int = Field(
        default=0,
        sa_column=Column(sa.Integer(), nullable=False, server_default=sa.text("0")),
    )
    observed_agents: List[str] = Field(
        default_factory=list,
        sa_column=Column(JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
    )
    fundamental_agent_effect: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )
    critic_effect: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )
    synthesizer_effect: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )
    cost_usd: Optional[Decimal] = Field(
        default=None,
        sa_column=Column(sa.Numeric(12, 6), nullable=True),
    )
    cost_breakdown: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )
    pricing_version: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=64), nullable=True),
    )
    technical_agent_effect: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )


class AgentRunStep(SQLModel, table=True):
    __tablename__ = "agent_run_steps"
    __table_args__ = (sa.UniqueConstraint("run_id", "sequence", name="uq_agent_run_steps_order"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: str = Field(foreign_key="agent_runs.run_id", nullable=False, index=True)
    sequence: int = Field(nullable=False)
    agent_name: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    status: str = Field(sa_column=Column(sa.String(length=16), nullable=False))
    tool_calls: List[str] = Field(default_factory=list, sa_column=Column(JSONB, nullable=False))
    latency_ms: float = Field(default=0.0, nullable=False)
    token_usage: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSONB, nullable=False))
    retries: int = Field(default=0, nullable=False)
    output: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    skip_reason: Optional[str] = Field(default=None, sa_column=Column(sa.String(length=255), nullable=True))


class StrategyBacktestRun(SQLModel, table=True):
    __tablename__ = "strategy_backtest_runs"
    __table_args__ = (
        sa.UniqueConstraint(
            "scope_key",
            "start_date",
            "as_of_date",
            "engine_version",
            "strategy_config_hash",
            name="uq_strategy_backtest_runs_cache",
        ),
    )

    run_id: str = Field(sa_column=Column(sa.String(length=36), primary_key=True))
    mode: str = Field(
        sa_column=Column(
            sa.String(length=16),
            sa.CheckConstraint(
                "mode IN ('single_ticker', 'portfolio')",
                name="ck_strategy_backtest_runs_mode",
            ),
            nullable=False,
        )
    )
    scope_key: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    ticker: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=16), nullable=True, index=True),
    )
    start_date: date = Field(sa_column=Column(sa.Date(), nullable=False))
    as_of_date: date = Field(sa_column=Column(sa.Date(), nullable=False, index=True))
    engine_version: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    strategy_config_hash: str = Field(
        sa_column=Column(sa.String(length=64), nullable=False, index=True)
    )
    strategy_config: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    cost_model: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    survivorship_caveat: str = Field(sa_column=Column(sa.Text(), nullable=False))
    total_trades: int = Field(sa_column=Column(sa.Integer(), nullable=False))
    win_rate: Optional[Decimal] = Field(
        default=None,
        sa_column=Column(sa.Numeric(8, 6), nullable=True),
    )
    gross_return_pct: Decimal = Field(sa_column=Column(sa.Numeric(12, 6), nullable=False))
    net_return_after_costs_pct: Decimal = Field(
        sa_column=Column(sa.Numeric(12, 6), nullable=False)
    )
    total_costs_eur: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    max_drawdown_eur: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    max_drawdown_pct: Decimal = Field(sa_column=Column(sa.Numeric(10, 6), nullable=False))
    phase1_drawdown_cap_eur: Decimal = Field(
        sa_column=Column(sa.Numeric(14, 4), nullable=False)
    )
    exceeded_drawdown_cap: bool = Field(sa_column=Column(sa.Boolean(), nullable=False))
    ending_equity_eur: Decimal = Field(sa_column=Column(sa.Numeric(14, 4), nullable=False))
    metrics_summary: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )


class TradeBacktestSnapshot(SQLModel, table=True):
    __tablename__ = "trade_backtest_snapshots"
    __table_args__ = (
        sa.UniqueConstraint(
            "client_order_id",
            name="uq_trade_backtest_snapshots_client_order_id",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    client_order_id: str = Field(sa_column=Column(sa.String(length=128), nullable=False))
    account_mode: str = Field(
        sa_column=Column(
            sa.String(length=16),
            sa.CheckConstraint(
                "account_mode IN ('paper', 'live')",
                name="ck_trade_backtest_snapshots_account_mode",
            ),
            nullable=False,
        )
    )
    ticker: str = Field(sa_column=Column(sa.String(length=16), nullable=False, index=True))
    broker_order_id: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=128), nullable=True),
    )
    trace_id: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=64), nullable=True, index=True),
    )
    agent_run_id: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=36), nullable=True),
    )
    symbol_backtest_run_id: str = Field(
        sa_column=Column(
            sa.String(length=36),
            sa.ForeignKey("strategy_backtest_runs.run_id"),
            nullable=False,
            index=True,
        )
    )
    portfolio_backtest_run_id: str = Field(
        sa_column=Column(
            sa.String(length=36),
            sa.ForeignKey("strategy_backtest_runs.run_id"),
            nullable=False,
            index=True,
        )
    )
    as_of_date: date = Field(sa_column=Column(sa.Date(), nullable=False, index=True))
    engine_version: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    strategy_config_hash: str = Field(sa_column=Column(sa.String(length=64), nullable=False))
    order_plan: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    symbol_summary: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    portfolio_summary: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False),
    )
    critic_verdict: Optional[str] = Field(
        default=None,
        sa_column=Column(sa.String(length=32), nullable=True),
    )
    critic_penalty: Optional[Decimal] = Field(
        default=None,
        sa_column=Column(sa.Numeric(6, 4), nullable=True),
    )
    critic_haircut_multiplier: Optional[Decimal] = Field(
        default=None,
        sa_column=Column(sa.Numeric(6, 4), nullable=True),
    )
    survivorship_caveat: str = Field(sa_column=Column(sa.Text(), nullable=False))
    submitted_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(sa.DateTime(timezone=True), nullable=True),
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(sa.DateTime(timezone=True), nullable=False, default=_utc_now),
    )
