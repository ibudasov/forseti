from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal, Optional, Sequence
from uuid import uuid4

from sqlalchemy.engine import Engine

from app.db.backtest_repository import (
    get_cached_backtest_run,
    save_backtest_run_idempotent,
)
from app.db.models import StrategyBacktestRun
from app.db.repository import get_security
from app.schemas.backtest import (
    BacktestCostModel,
    BacktestMetricsSummary,
    BacktestRunRequest,
    BacktestRunResponse,
    BacktestStrategyConfig,
    SimulatedTrade,
)
from app.services.analyzer import validate_and_normalize_ticker
from app.services.backtest.config import (
    BACKTEST_ENGINE_VERSION,
    build_scope_key,
    compute_strategy_config_hash,
)
from app.services.backtest.data_loader import UnknownTickerError, load_backtest_dataset
from app.services.backtest.simulator import SimulationResult, run_walk_forward_simulation
from app.services.redaction import sanitize_payload

DEFAULT_LOOKBACK_DAYS = 365


def run_backtest_from_request(
    request: BacktestRunRequest,
    *,
    engine: Optional[Engine] = None,
) -> BacktestRunResponse:
    """Execute or retrieve a backtest from a validated `BacktestRunRequest`."""
    return run_backtest(
        mode=request.mode,
        ticker=request.ticker,
        tickers=request.tickers,
        start_date=request.start_date,
        as_of_date=request.as_of_date,
        strategy_config=request.strategy_config,
        use_cache=request.use_cache,
        engine=engine,
    )


def run_backtest(
    *,
    mode: Literal["single_ticker", "portfolio"],
    ticker: Optional[str] = None,
    tickers: Optional[Sequence[str]] = None,
    start_date: Optional[date] = None,
    as_of_date: Optional[date] = None,
    strategy_config: Optional[BacktestStrategyConfig] = None,
    use_cache: bool = True,
    engine_version: str = BACKTEST_ENGINE_VERSION,
    engine: Optional[Engine] = None,
) -> BacktestRunResponse:
    """Run or fetch a cached deterministic strategy backtest."""
    normalized_ticker = _validate_scope_inputs(mode=mode, ticker=ticker)
    resolved_as_of = as_of_date or datetime.now(timezone.utc).date()
    resolved_start = start_date or (resolved_as_of - timedelta(days=DEFAULT_LOOKBACK_DAYS))
    if resolved_start > resolved_as_of:
        raise ValueError("start_date must be on or before as_of_date.")

    if normalized_ticker is not None and get_security(normalized_ticker, engine=engine) is None:
        raise UnknownTickerError(normalized_ticker)

    config = strategy_config or BacktestStrategyConfig()
    scope_key = build_scope_key(mode, ticker=normalized_ticker, tickers=tickers)
    config_hash = compute_strategy_config_hash(config)

    if use_cache:
        cached = get_cached_backtest_run(
            scope_key=scope_key,
            start_date=resolved_start,
            as_of_date=resolved_as_of,
            engine_version=engine_version,
            strategy_config_hash=config_hash,
            engine=engine,
        )
        if cached is not None:
            return _response_from_cached_run(cached)

    dataset = load_backtest_dataset(
        start_date=resolved_start,
        as_of_date=resolved_as_of,
        ticker=normalized_ticker,
        tickers=tickers,
        engine=engine,
    )
    simulation = run_walk_forward_simulation(
        dataset,
        config,
        engine_version=engine_version,
    )
    candidate = _build_run_record(
        mode=mode,
        scope_key=scope_key,
        ticker=normalized_ticker,
        start_date=resolved_start,
        as_of_date=resolved_as_of,
        engine_version=engine_version,
        config_hash=config_hash,
        config=config,
        simulation=simulation,
    )
    persisted = save_backtest_run_idempotent(candidate, engine=engine)
    cache_hit = use_cache and persisted.run_id != candidate.run_id
    return BacktestRunResponse(
        run_id=persisted.run_id,
        mode=mode,
        scope_key=scope_key,
        ticker=normalized_ticker,
        start_date=resolved_start,
        as_of_date=resolved_as_of,
        cache_hit=cache_hit,
        engine_version=engine_version,
        strategy_config_hash=config_hash,
        strategy_config=config,
        cost_model=config.cost_model,
        survivorship_caveat=simulation.metrics.survivorship_caveat,
        metrics=simulation.metrics,
        trades=simulation.trades,
        created_at=persisted.created_at,
    )


def _validate_scope_inputs(
    *,
    mode: Literal["single_ticker", "portfolio"],
    ticker: Optional[str],
) -> Optional[str]:
    if mode == "single_ticker":
        if not ticker:
            raise ValueError("ticker is required when mode is 'single_ticker'.")
        return validate_and_normalize_ticker(ticker)
    if ticker is not None:
        raise ValueError("ticker must be omitted when mode is 'portfolio'.")
    return None


def _build_run_record(
    *,
    mode: Literal["single_ticker", "portfolio"],
    scope_key: str,
    ticker: Optional[str],
    start_date: date,
    as_of_date: date,
    engine_version: str,
    config_hash: str,
    config: BacktestStrategyConfig,
    simulation: SimulationResult,
) -> StrategyBacktestRun:
    metrics = simulation.metrics
    metrics_payload = {
        **metrics.model_dump(mode="json"),
        "trades": [trade.model_dump(mode="json") for trade in simulation.trades],
    }
    return StrategyBacktestRun(
        run_id=str(uuid4()),
        mode=mode,
        scope_key=scope_key,
        ticker=ticker,
        start_date=start_date,
        as_of_date=as_of_date,
        engine_version=engine_version,
        strategy_config_hash=config_hash,
        strategy_config=_sanitize_mapping(config.model_dump(mode="json")),
        cost_model=_sanitize_mapping(config.cost_model.model_dump(mode="json")),
        survivorship_caveat=metrics.survivorship_caveat,
        total_trades=metrics.total_trades,
        win_rate=metrics.win_rate,
        gross_return_pct=metrics.gross_return_pct,
        net_return_after_costs_pct=metrics.net_return_after_costs_pct,
        total_costs_eur=metrics.total_costs_eur,
        max_drawdown_eur=metrics.max_drawdown_eur,
        max_drawdown_pct=metrics.max_drawdown_pct,
        phase1_drawdown_cap_eur=metrics.phase1_drawdown_cap_eur,
        exceeded_drawdown_cap=metrics.exceeded_drawdown_cap,
        ending_equity_eur=metrics.ending_equity_eur,
        metrics_summary=_sanitize_mapping(metrics_payload),
    )


def _response_from_cached_run(row: StrategyBacktestRun) -> BacktestRunResponse:
    config = BacktestStrategyConfig.model_validate(row.strategy_config)
    cost_model = (
        BacktestCostModel.model_validate(row.cost_model)
        if row.cost_model
        else config.cost_model
    )
    summary = row.metrics_summary or {}
    raw_trades = summary.get("trades", [])
    trades = [SimulatedTrade.model_validate(item) for item in raw_trades]
    starting_equity = Decimal(str(summary.get("starting_equity_eur", config.account_size_eur)))
    peak_equity = Decimal(str(summary.get("peak_equity_eur", starting_equity)))
    metrics = BacktestMetricsSummary(
        total_trades=row.total_trades,
        closed_trades=int(summary.get("closed_trades", row.total_trades)),
        open_trades=int(summary.get("open_trades", 0)),
        winning_trades=int(summary.get("winning_trades", 0)),
        losing_trades=int(summary.get("losing_trades", 0)),
        win_rate=row.win_rate,
        expectancy_r=_optional_decimal(summary.get("expectancy_r")),
        sharpe_ratio=_optional_decimal(summary.get("sharpe_ratio")),
        gross_return_pct=row.gross_return_pct,
        net_return_after_costs_pct=row.net_return_after_costs_pct,
        total_costs_eur=row.total_costs_eur,
        max_drawdown_eur=row.max_drawdown_eur,
        max_drawdown_pct=row.max_drawdown_pct,
        phase1_drawdown_cap_eur=row.phase1_drawdown_cap_eur,
        exceeded_drawdown_cap=row.exceeded_drawdown_cap,
        starting_equity_eur=starting_equity,
        ending_equity_eur=row.ending_equity_eur,
        peak_equity_eur=peak_equity,
        cancelled_orders=int(summary.get("cancelled_orders", 0)),
        sessions_evaluated=int(summary.get("sessions_evaluated", 0)),
        survivorship_caveat=row.survivorship_caveat,
        engine_version=row.engine_version,
        strategy_config_hash=row.strategy_config_hash,
    )
    mode: Literal["single_ticker", "portfolio"] = (
        "single_ticker" if row.mode == "single_ticker" else "portfolio"
    )
    return BacktestRunResponse(
        run_id=row.run_id,
        mode=mode,
        scope_key=row.scope_key,
        ticker=row.ticker,
        start_date=row.start_date,
        as_of_date=row.as_of_date,
        cache_hit=True,
        engine_version=row.engine_version,
        strategy_config_hash=row.strategy_config_hash,
        strategy_config=config,
        cost_model=cost_model,
        survivorship_caveat=row.survivorship_caveat,
        metrics=metrics,
        trades=trades,
        created_at=row.created_at,
    )


def _optional_decimal(value: Any) -> Optional[Decimal]:
    if value is None or value == "":
        return None
    return Decimal(str(value))


def _sanitize_mapping(payload: dict[str, Any]) -> dict[str, Any]:
    sanitized = sanitize_payload(payload)
    return sanitized if isinstance(sanitized, dict) else {}
