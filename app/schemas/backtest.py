from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.services.analyzer import validate_and_normalize_ticker


class BacktestCostModel(BaseModel):
    """Transaction cost model applied per executed fill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slippage_bps: Decimal = Field(default=Decimal("5.0"), ge=Decimal("0"))
    spread_bps: Decimal = Field(default=Decimal("5.0"), ge=Decimal("0"))
    fx_fee_bps: Decimal = Field(default=Decimal("0.0"), ge=Decimal("0"))
    commission_per_order_eur: Decimal = Field(default=Decimal("0.0"), ge=Decimal("0"))


class BacktestStrategyConfig(BaseModel):
    """Strategy, sizing, exit, and portfolio-risk parameters for deterministic backtesting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Baseline & #308 sizing / FX / trade geometry hooks
    account_size_eur: Decimal = Field(default=Decimal("10000.00"), gt=Decimal("0"))
    risk_percentage: Decimal = Field(default=Decimal("0.01"), gt=Decimal("0"), le=Decimal("1"))
    max_position_size_eur: Optional[Decimal] = Field(default=None, gt=Decimal("0"))
    fx_eur_per_usd: Decimal = Field(default=Decimal("1.0"), gt=Decimal("0"))
    tp1_policy: Literal["swing_high_60", "r_multiple"] = "swing_high_60"
    tp1_r_multiple: Optional[Decimal] = Field(default=None, gt=Decimal("0"))
    tp2_r_multiple: Decimal = Field(default=Decimal("2.0"), gt=Decimal("0"))
    tp1_partial_exit_pct: Decimal = Field(
        default=Decimal("0.5"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    trailing_stop_policy: Literal["none", "breakeven_after_tp1", "atr_trail"] = "none"
    trailing_atr_multiple: Decimal = Field(default=Decimal("2.0"), gt=Decimal("0"))
    time_stop_sessions: int = Field(default=40, ge=1)
    order_expiry_sessions: Optional[int] = Field(default=None, ge=1)
    phase1_max_drawdown_cap_eur: Decimal = Field(default=Decimal("1000.00"), gt=Decimal("0"))

    # #310 portfolio risk hooks (all optional / uncapped by default)
    max_portfolio_heat_pct: Optional[Decimal] = Field(
        default=None,
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    max_positions_per_sector: Optional[int] = Field(default=None, ge=1)
    max_sector_heat_pct: Optional[Decimal] = Field(
        default=None,
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    max_open_positions: Optional[int] = Field(default=None, ge=1)
    slot_ranking: Literal[
        "confidence_desc",
        "risk_reward_desc",
        "ticker_asc",
        "risk_reward_x_confidence",
        "cross_sectional_rs",
    ] = "confidence_desc"
    critic_haircut_ablation_mode: Literal["off", "soft_penalty_by_score"] = "off"
    critic_soft_penalty_score_max: int = Field(default=8, ge=0, le=11)
    critic_soft_penalty_amount: Decimal = Field(
        default=Decimal("0.05"),
        gt=Decimal("0"),
        le=Decimal("0.10"),
    )
    drawdown_throttle_eur: Optional[Decimal] = Field(default=None, gt=Decimal("0"))
    drawdown_throttle_pct: Optional[Decimal] = Field(
        default=None,
        gt=Decimal("0"),
        lt=Decimal("1"),
    )
    drawdown_throttle_mode: Literal["halt", "scale_risk"] = "halt"
    drawdown_risk_multiplier: Decimal = Field(
        default=Decimal("0.5"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )

    cost_model: BacktestCostModel = Field(default_factory=BacktestCostModel)

    @model_validator(mode="after")
    def _validate_tp1_policy(self) -> "BacktestStrategyConfig":
        if self.tp1_policy == "r_multiple" and (
            self.tp1_r_multiple is None or self.tp1_r_multiple <= Decimal("0")
        ):
            raise ValueError("tp1_r_multiple must be > 0 when tp1_policy is 'r_multiple'.")
        return self


class SimulatedTrade(BaseModel):
    """Single simulated position lifecycle from signal to exit or mark-to-market."""

    ticker: str
    sector_tag: Optional[str] = None
    signal_date: date
    fill_date: date
    exit_date: Optional[date] = None
    status: Literal["open", "closed"]
    shares: int
    remaining_shares: int
    limit_price: Decimal
    entry_fill_price: Decimal
    initial_stop_loss: Decimal
    active_stop: Decimal
    take_profit_1: Decimal
    take_profit_2: Decimal
    time_stop_at: date
    tp1_hit: bool = False
    tp1_exit_date: Optional[date] = None
    tp1_exit_price: Optional[Decimal] = None
    tp1_shares: int = 0
    exit_price: Optional[Decimal] = None
    exit_reason: Optional[str] = None
    gross_pnl_eur: Decimal
    net_pnl_eur: Decimal
    costs_eur: Decimal
    gross_return_pct: Decimal
    net_return_pct: Decimal
    confidence: Optional[Decimal] = None
    risk_reward: Optional[Decimal] = None
    critic_penalty: Optional[Decimal] = None
    critic_haircut_multiplier: Optional[Decimal] = None
    warnings: list[str] = Field(default_factory=list)


class BacktestMetricsSummary(BaseModel):
    """Aggregate performance, drawdown, and provenance metrics for a backtest run."""

    total_trades: int = 0
    closed_trades: int = 0
    open_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: Optional[Decimal] = None
    expectancy_r: Optional[Decimal] = None
    sharpe_ratio: Optional[Decimal] = None
    gross_return_pct: Decimal
    net_return_after_costs_pct: Decimal
    total_costs_eur: Decimal
    max_drawdown_eur: Decimal
    max_drawdown_pct: Decimal
    phase1_drawdown_cap_eur: Decimal
    exceeded_drawdown_cap: bool
    starting_equity_eur: Decimal
    ending_equity_eur: Decimal
    peak_equity_eur: Decimal
    cancelled_orders: int = 0
    sessions_evaluated: int = 0
    survivorship_caveat: str
    engine_version: str
    strategy_config_hash: str


class BacktestRunRequest(BaseModel):
    """Request payload for running or retrieving a deterministic strategy backtest."""

    mode: Literal["single_ticker", "portfolio"]
    ticker: Optional[str] = None
    tickers: Optional[list[str]] = None
    start_date: Optional[date] = None
    as_of_date: Optional[date] = None
    strategy_config: Optional[BacktestStrategyConfig] = None
    use_cache: bool = True

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return validate_and_normalize_ticker(value)

    @field_validator("tickers")
    @classmethod
    def _normalize_tickers(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is None:
            return None
        return [validate_and_normalize_ticker(item) for item in value]

    @model_validator(mode="after")
    def _validate_request_scope(self) -> "BacktestRunRequest":
        if self.mode == "single_ticker" and not self.ticker:
            raise ValueError("ticker is required when mode is 'single_ticker'.")
        if self.mode == "portfolio" and self.ticker is not None:
            raise ValueError("ticker must be omitted when mode is 'portfolio'.")
        if (
            self.start_date is not None
            and self.as_of_date is not None
            and self.start_date > self.as_of_date
        ):
            raise ValueError("start_date must be on or before as_of_date.")
        return self


class BacktestRunResponse(BaseModel):
    """Response payload returned for a cached or freshly simulated backtest run."""

    run_id: str
    mode: Literal["single_ticker", "portfolio"]
    scope_key: str
    ticker: Optional[str] = None
    start_date: date
    as_of_date: date
    cache_hit: bool
    engine_version: str
    strategy_config_hash: str
    strategy_config: BacktestStrategyConfig
    cost_model: BacktestCostModel
    survivorship_caveat: str
    metrics: BacktestMetricsSummary
    trades: list[SimulatedTrade] = Field(default_factory=list)
    created_at: datetime


class TradeBacktestSnapshotRequest(BaseModel):
    """Request payload to attach symbol + portfolio backtests to a submitted order."""

    client_order_id: str = Field(min_length=1, max_length=128)
    account_mode: Literal["paper", "live"]
    ticker: str
    broker_order_id: Optional[str] = Field(default=None, max_length=128)
    trace_id: Optional[str] = Field(default=None, max_length=64)
    agent_run_id: Optional[str] = Field(default=None, max_length=36)
    as_of_date: Optional[date] = None
    start_date: Optional[date] = None
    order_plan: dict[str, Any] = Field(default_factory=dict)
    strategy_config: Optional[BacktestStrategyConfig] = None
    submitted_at: Optional[datetime] = None
    critic_verdict: Optional[str] = Field(default=None, max_length=32)
    critic_penalty: Optional[Decimal] = Field(
        default=None,
        ge=Decimal("0"),
        le=Decimal("1"),
    )
    critic_haircut_multiplier: Optional[Decimal] = Field(
        default=None,
        gt=Decimal("0"),
        le=Decimal("1"),
    )

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return validate_and_normalize_ticker(value)

    @model_validator(mode="after")
    def _validate_dates(self) -> "TradeBacktestSnapshotRequest":
        if (
            self.start_date is not None
            and self.as_of_date is not None
            and self.start_date > self.as_of_date
        ):
            raise ValueError("start_date must be on or before as_of_date.")
        return self


class TradeBacktestSnapshotResponse(BaseModel):
    """Persisted trade-time backtest snapshot linked to symbol & portfolio runs."""

    id: int
    client_order_id: str
    account_mode: Literal["paper", "live"]
    ticker: str
    broker_order_id: Optional[str] = None
    trace_id: Optional[str] = None
    agent_run_id: Optional[str] = None
    symbol_backtest_run_id: str
    portfolio_backtest_run_id: str
    as_of_date: date
    engine_version: str
    strategy_config_hash: str
    order_plan: dict[str, Any]
    symbol_summary: dict[str, Any]
    portfolio_summary: dict[str, Any]
    critic_verdict: Optional[str] = Field(default=None, max_length=32)
    critic_penalty: Optional[Decimal] = Field(
        default=None,
        ge=Decimal("0"),
        le=Decimal("1"),
    )
    critic_haircut_multiplier: Optional[Decimal] = Field(
        default=None,
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    survivorship_caveat: str
    submitted_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class TradeBacktestSnapshotListResponse(BaseModel):
    """Paginated list of persisted trade-time backtest snapshots."""

    items: list[TradeBacktestSnapshotResponse]
    total: int
