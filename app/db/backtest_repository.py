"""Persistence helpers for deterministic strategy backtests and trade-time snapshots."""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Optional

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine
from sqlmodel import select

from app.db.models import StrategyBacktestRun, TradeBacktestSnapshot
from app.db.session import get_engine, get_session
from app.services.redaction import sanitize_payload


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def _sanitize_mapping(value: dict[str, Any]) -> dict[str, Any]:
    sanitized = sanitize_payload(value)
    return sanitized if isinstance(sanitized, dict) else {}


def _apply_snapshot_filters(
    stmt: Any,
    *,
    ticker: Optional[str] = None,
    account_mode: Optional[str] = None,
    client_order_id: Optional[str] = None,
) -> Any:
    if ticker is not None:
        stmt = stmt.where(TradeBacktestSnapshot.ticker == _normalize_ticker(ticker))
    if account_mode is not None:
        stmt = stmt.where(TradeBacktestSnapshot.account_mode == account_mode)
    if client_order_id is not None:
        stmt = stmt.where(TradeBacktestSnapshot.client_order_id == client_order_id)
    return stmt


def get_backtest_run(
    run_id: str,
    engine: Optional[Engine] = None,
) -> Optional[StrategyBacktestRun]:
    target_engine = engine or get_engine()
    with get_session(target_engine) as session:
        return session.get(StrategyBacktestRun, run_id)


def get_cached_backtest_run(
    scope_key: str,
    start_date: date,
    as_of_date: date,
    engine_version: str,
    strategy_config_hash: str,
    engine: Optional[Engine] = None,
) -> Optional[StrategyBacktestRun]:
    target_engine = engine or get_engine()
    stmt = (
        select(StrategyBacktestRun)
        .where(StrategyBacktestRun.scope_key == scope_key)
        .where(StrategyBacktestRun.start_date == start_date)
        .where(StrategyBacktestRun.as_of_date == as_of_date)
        .where(StrategyBacktestRun.engine_version == engine_version)
        .where(StrategyBacktestRun.strategy_config_hash == strategy_config_hash)
    )
    with get_session(target_engine) as session:
        return session.exec(stmt).first()


def save_backtest_run_idempotent(
    run: StrategyBacktestRun,
    engine: Optional[Engine] = None,
) -> StrategyBacktestRun:
    target_engine = engine or get_engine()
    payload = run.model_dump(exclude_none=False)
    if payload.get("ticker") is not None:
        payload["ticker"] = _normalize_ticker(str(payload["ticker"]))
    payload["strategy_config"] = _sanitize_mapping(run.strategy_config)
    payload["cost_model"] = _sanitize_mapping(run.cost_model)
    payload["metrics_summary"] = _sanitize_mapping(run.metrics_summary)

    stmt = pg_insert(StrategyBacktestRun.__table__).values(payload)
    stmt = stmt.on_conflict_do_nothing(constraint="uq_strategy_backtest_runs_cache")

    select_stmt = (
        select(StrategyBacktestRun)
        .where(StrategyBacktestRun.scope_key == run.scope_key)
        .where(StrategyBacktestRun.start_date == run.start_date)
        .where(StrategyBacktestRun.as_of_date == run.as_of_date)
        .where(StrategyBacktestRun.engine_version == run.engine_version)
        .where(StrategyBacktestRun.strategy_config_hash == run.strategy_config_hash)
    )
    with get_session(target_engine) as session:
        session.execute(stmt)
        session.commit()
        return session.exec(select_stmt).one()


def upsert_trade_backtest_snapshot(
    snapshot: TradeBacktestSnapshot,
    engine: Optional[Engine] = None,
) -> TradeBacktestSnapshot:
    target_engine = engine or get_engine()
    payload = snapshot.model_dump(exclude_none=False)
    payload.pop("id", None)
    payload["ticker"] = _normalize_ticker(snapshot.ticker)
    payload["order_plan"] = _sanitize_mapping(snapshot.order_plan)
    payload["symbol_summary"] = _sanitize_mapping(snapshot.symbol_summary)
    payload["portfolio_summary"] = _sanitize_mapping(snapshot.portfolio_summary)
    payload["updated_at"] = datetime.now(timezone.utc)

    stmt = pg_insert(TradeBacktestSnapshot.__table__).values(payload)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_trade_backtest_snapshots_client_order_id",
        set_={
            "account_mode": stmt.excluded.account_mode,
            "ticker": stmt.excluded.ticker,
            "broker_order_id": stmt.excluded.broker_order_id,
            "trace_id": stmt.excluded.trace_id,
            "agent_run_id": stmt.excluded.agent_run_id,
            "symbol_backtest_run_id": stmt.excluded.symbol_backtest_run_id,
            "portfolio_backtest_run_id": stmt.excluded.portfolio_backtest_run_id,
            "as_of_date": stmt.excluded.as_of_date,
            "engine_version": stmt.excluded.engine_version,
            "strategy_config_hash": stmt.excluded.strategy_config_hash,
            "order_plan": stmt.excluded.order_plan,
            "symbol_summary": stmt.excluded.symbol_summary,
            "portfolio_summary": stmt.excluded.portfolio_summary,
            "critic_verdict": stmt.excluded.critic_verdict,
            "critic_penalty": stmt.excluded.critic_penalty,
            "critic_haircut_multiplier": stmt.excluded.critic_haircut_multiplier,
            "survivorship_caveat": stmt.excluded.survivorship_caveat,
            "submitted_at": stmt.excluded.submitted_at,
            "updated_at": stmt.excluded.updated_at,
        },
    )

    select_stmt = select(TradeBacktestSnapshot).where(
        TradeBacktestSnapshot.client_order_id == snapshot.client_order_id
    )
    with get_session(target_engine) as session:
        session.execute(stmt)
        session.commit()
        return session.exec(select_stmt).one()


def list_trade_backtest_snapshots(
    *,
    ticker: Optional[str] = None,
    account_mode: Optional[str] = None,
    client_order_id: Optional[str] = None,
    limit: int = 50,
    engine: Optional[Engine] = None,
) -> list[TradeBacktestSnapshot]:
    target_engine = engine or get_engine()
    stmt = _apply_snapshot_filters(
        select(TradeBacktestSnapshot),
        ticker=ticker,
        account_mode=account_mode,
        client_order_id=client_order_id,
    )
    table = TradeBacktestSnapshot.__table__
    stmt = stmt.order_by(
        table.c.created_at.desc(),
        table.c.id.desc(),
    ).limit(limit)
    with get_session(target_engine) as session:
        return list(session.exec(stmt).all())


def count_trade_backtest_snapshots(
    *,
    ticker: Optional[str] = None,
    account_mode: Optional[str] = None,
    client_order_id: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> int:
    target_engine = engine or get_engine()
    stmt = _apply_snapshot_filters(
        select(func.count()).select_from(TradeBacktestSnapshot),
        ticker=ticker,
        account_mode=account_mode,
        client_order_id=client_order_id,
    )
    with get_session(target_engine) as session:
        return int(session.exec(stmt).one())
