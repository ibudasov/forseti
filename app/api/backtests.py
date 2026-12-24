"""Authenticated API endpoints for deterministic strategy backtests and trade snapshots."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hmac
import logging
from typing import Any, Callable, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.db.backtest_repository import (
    count_trade_backtest_snapshots,
    list_trade_backtest_snapshots,
    upsert_trade_backtest_snapshot,
)
from app.db.models import TradeBacktestSnapshot
from app.db.repository import get_latest_eur_usd, get_security
from app.db.session import get_engine
from app.schemas.backtest import (
    BacktestRunRequest,
    BacktestRunResponse,
    BacktestStrategyConfig,
    TradeBacktestSnapshotListResponse,
    TradeBacktestSnapshotRequest,
    TradeBacktestSnapshotResponse,
)
from app.services.backtest.data_loader import UnknownTickerError
from app.services.backtest.runner import (
    DEFAULT_LOOKBACK_DAYS,
    run_backtest,
    run_backtest_from_request,
)
from app.services.redaction import sanitize_payload
from app.services.time_stop import TimeStopCalculationError
from app.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def get_backtest_settings() -> Settings:
    return get_settings()


def get_backtest_token_verifier() -> Optional[Callable[[str], bool]]:
    """Return an optional token verifier callable (e.g., OIDC verifier override)."""
    return None


def get_backtest_engine(request: Request) -> Engine:
    from app.main import get_analysis_engine

    override = request.app.dependency_overrides.get(get_analysis_engine)
    if override is not None:
        return override()
    return get_engine()


def _parse_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if authorization is None:
        return None
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return ""
    return parts[1].strip()


def require_backtest_auth(
    request: Request,
    settings: Settings = Depends(get_backtest_settings),
    token_verifier: Optional[Callable[[str], bool]] = Depends(get_backtest_token_verifier),
) -> Optional[str]:
    """Enforce Bearer auth on /backtests/* when required or when Authorization is supplied."""
    auth_header = request.headers.get("authorization")
    auth_required = settings.APP_ENV == "cloud" or settings.BACKTEST_REQUIRE_AUTH
    if auth_header is None:
        if auth_required:
            raise HTTPException(
                status_code=401,
                detail="missing_bearer_token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    token = _parse_bearer_token(auth_header)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="invalid_bearer_token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    expected_token = (settings.BACKTEST_BEARER_TOKEN or "").strip()
    if expected_token and not hmac.compare_digest(token, expected_token):
        raise HTTPException(
            status_code=401,
            detail="invalid_bearer_token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if token_verifier is not None and not token_verifier(token):
        raise HTTPException(
            status_code=401,
            detail="invalid_bearer_token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token


def build_default_snapshot_strategy_config(
    settings: Settings,
    *,
    as_of_date: date,
    engine: Engine,
) -> BacktestStrategyConfig:
    """Build a BacktestStrategyConfig aligned with live Settings and PIT EUR/USD FX."""
    eur_usd = get_latest_eur_usd(engine=engine, as_of_date=as_of_date)
    fx_eur_per_usd = (
        (Decimal("1") / eur_usd).quantize(Decimal("0.000001"))
        if eur_usd is not None and eur_usd > Decimal("0")
        else Decimal("1.0")
    )
    tp1_policy = settings.TP1_POLICY
    return BacktestStrategyConfig(
        account_size_eur=Decimal(str(settings.ACCOUNT_CAPITAL_EUR)),
        risk_percentage=Decimal(str(settings.RISK_PER_TRADE_PCT)),
        max_position_size_eur=(
            Decimal(str(settings.MAX_POSITION_SIZE_EUR))
            if settings.MAX_POSITION_SIZE_EUR is not None
            else None
        ),
        fx_eur_per_usd=fx_eur_per_usd,
        tp1_policy=tp1_policy,
        tp1_r_multiple=Decimal(str(settings.TP1_R_MULTIPLE)) if tp1_policy == "r_multiple" else None,
        tp2_r_multiple=Decimal(str(settings.TP2_R_MULTIPLE)),
        phase1_max_drawdown_cap_eur=(
            Decimal(str(settings.PHASE1_MAX_RISK_EUR))
            if settings.PHASE1_MAX_RISK_EUR is not None
            else Decimal("1000.00")
        ),
    )


router = APIRouter(
    prefix="/backtests",
    tags=["backtests"],
    dependencies=[Depends(require_backtest_auth)],
)


def _sanitize_dict(payload: dict[str, Any]) -> dict[str, Any]:
    sanitized = sanitize_payload(payload)
    return sanitized if isinstance(sanitized, dict) else {}


def _resolve_critic_verdict(payload: TradeBacktestSnapshotRequest) -> Optional[str]:
    if payload.critic_verdict is not None:
        cleaned = payload.critic_verdict.strip()
        return cleaned if cleaned else None
    raw = payload.order_plan.get("critic_verdict")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 32:
        return None
    return cleaned


def _coerce_bounded_decimal(
    raw: Any,
    *,
    min_value: Decimal,
    max_value: Decimal,
    allow_min: bool,
) -> Optional[Decimal]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        parsed = raw if isinstance(raw, Decimal) else Decimal(str(raw).strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not parsed.is_finite():
        return None
    quantized = parsed.quantize(Decimal("0.0001"))
    lower_ok = quantized >= min_value if allow_min else quantized > min_value
    if not lower_ok or quantized > max_value:
        return None
    return parsed


def _resolve_critic_fields(
    payload: TradeBacktestSnapshotRequest,
) -> tuple[Optional[str], Optional[Decimal], Optional[Decimal]]:
    critic_verdict = _resolve_critic_verdict(payload)
    critic_penalty = (
        payload.critic_penalty
        if payload.critic_penalty is not None
        else _coerce_bounded_decimal(
            payload.order_plan.get("critic_penalty"),
            min_value=Decimal("0"),
            max_value=Decimal("1"),
            allow_min=True,
        )
    )
    critic_haircut_multiplier = (
        payload.critic_haircut_multiplier
        if payload.critic_haircut_multiplier is not None
        else _coerce_bounded_decimal(
            payload.order_plan.get("critic_haircut_multiplier"),
            min_value=Decimal("0"),
            max_value=Decimal("1"),
            allow_min=False,
        )
    )
    return critic_verdict, critic_penalty, critic_haircut_multiplier


def _coerce_account_mode(value: str) -> Literal["paper", "live"]:
    if value == "live":
        return "live"
    if value == "paper":
        return "paper"
    raise ValueError(f"Unsupported account_mode: {value!r}")


def _snapshot_to_response(row: TradeBacktestSnapshot) -> TradeBacktestSnapshotResponse:
    if row.id is None:
        raise RuntimeError("Persisted TradeBacktestSnapshot is missing primary key id.")
    return TradeBacktestSnapshotResponse(
        id=row.id,
        client_order_id=row.client_order_id,
        account_mode=_coerce_account_mode(row.account_mode),
        ticker=row.ticker,
        broker_order_id=row.broker_order_id,
        trace_id=row.trace_id,
        agent_run_id=row.agent_run_id,
        symbol_backtest_run_id=row.symbol_backtest_run_id,
        portfolio_backtest_run_id=row.portfolio_backtest_run_id,
        as_of_date=row.as_of_date,
        engine_version=row.engine_version,
        strategy_config_hash=row.strategy_config_hash,
        order_plan=row.order_plan,
        symbol_summary=row.symbol_summary,
        portfolio_summary=row.portfolio_summary,
        critic_verdict=row.critic_verdict,
        critic_penalty=row.critic_penalty,
        critic_haircut_multiplier=row.critic_haircut_multiplier,
        survivorship_caveat=row.survivorship_caveat,
        submitted_at=row.submitted_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _resolve_snapshot_window(
    start_date: Optional[date],
    as_of_date: Optional[date],
) -> tuple[date, date]:
    resolved_as_of = as_of_date or datetime.now(timezone.utc).date()
    resolved_start = start_date or (resolved_as_of - timedelta(days=DEFAULT_LOOKBACK_DAYS))
    if resolved_start > resolved_as_of:
        raise ValueError("start_date must be on or before as_of_date.")
    return resolved_start, resolved_as_of


@router.post(
    "/run",
    response_model=BacktestRunResponse,
    operation_id="run_backtest",
    description="Run or retrieve a cached deterministic single-ticker or portfolio strategy backtest.",
)
def post_run_backtest(
    payload: BacktestRunRequest,
    engine: Engine = Depends(get_backtest_engine),
) -> BacktestRunResponse:
    try:
        return run_backtest_from_request(payload, engine=engine)
    except HTTPException:
        raise
    except UnknownTickerError as exc:
        raise HTTPException(status_code=404, detail=f"ticker_not_found: {exc.ticker}") from exc
    except TimeStopCalculationError as exc:
        logger.exception("backtest_run_time_stop_failed", extra={"ticker": payload.ticker})
        raise HTTPException(status_code=503, detail="time_stop_calculation_failed") from exc
    except SQLAlchemyError as exc:
        logger.exception("backtest_run_database_failed", extra={"ticker": payload.ticker})
        raise HTTPException(status_code=503, detail="database_unavailable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/trade-snapshots",
    response_model=TradeBacktestSnapshotResponse,
    operation_id="create_trade_backtest_snapshot",
    description=(
        "Run or retrieve cached symbol and portfolio backtests as of trade time "
        "and persist an idempotent, redacted trade backtest snapshot."
    ),
)
def post_trade_backtest_snapshot(
    payload: TradeBacktestSnapshotRequest,
    engine: Engine = Depends(get_backtest_engine),
    settings: Settings = Depends(get_backtest_settings),
) -> TradeBacktestSnapshotResponse:
    try:
        if get_security(payload.ticker, engine=engine) is None:
            raise HTTPException(status_code=404, detail=f"ticker_not_found: {payload.ticker}")

        resolved_start, resolved_as_of = _resolve_snapshot_window(
            payload.start_date,
            payload.as_of_date,
        )
        effective_strategy_config = payload.strategy_config or build_default_snapshot_strategy_config(
            settings,
            as_of_date=resolved_as_of,
            engine=engine,
        )
        symbol_run = run_backtest(
            mode="single_ticker",
            ticker=payload.ticker,
            start_date=resolved_start,
            as_of_date=resolved_as_of,
            strategy_config=effective_strategy_config,
            use_cache=True,
            engine=engine,
        )
        portfolio_run = run_backtest(
            mode="portfolio",
            start_date=resolved_start,
            as_of_date=resolved_as_of,
            strategy_config=effective_strategy_config,
            use_cache=True,
            engine=engine,
        )
        critic_verdict, critic_penalty, critic_haircut_multiplier = _resolve_critic_fields(payload)
        snapshot = TradeBacktestSnapshot(
            client_order_id=payload.client_order_id,
            account_mode=payload.account_mode,
            ticker=payload.ticker,
            broker_order_id=payload.broker_order_id,
            trace_id=payload.trace_id,
            agent_run_id=payload.agent_run_id,
            symbol_backtest_run_id=symbol_run.run_id,
            portfolio_backtest_run_id=portfolio_run.run_id,
            as_of_date=symbol_run.as_of_date,
            engine_version=symbol_run.engine_version,
            strategy_config_hash=symbol_run.strategy_config_hash,
            order_plan=_sanitize_dict(payload.order_plan),
            symbol_summary=_sanitize_dict(symbol_run.metrics.model_dump(mode="json")),
            portfolio_summary=_sanitize_dict(portfolio_run.metrics.model_dump(mode="json")),
            critic_verdict=critic_verdict,
            critic_penalty=critic_penalty,
            critic_haircut_multiplier=critic_haircut_multiplier,
            survivorship_caveat=symbol_run.survivorship_caveat,
            submitted_at=payload.submitted_at,
        )
        persisted = upsert_trade_backtest_snapshot(snapshot, engine=engine)
        return _snapshot_to_response(persisted)
    except HTTPException:
        raise
    except UnknownTickerError as exc:
        raise HTTPException(status_code=404, detail=f"ticker_not_found: {exc.ticker}") from exc
    except TimeStopCalculationError as exc:
        logger.exception("trade_snapshot_time_stop_failed", extra={"ticker": payload.ticker})
        raise HTTPException(status_code=503, detail="time_stop_calculation_failed") from exc
    except SQLAlchemyError as exc:
        logger.exception("trade_snapshot_database_failed", extra={"ticker": payload.ticker})
        raise HTTPException(status_code=503, detail="database_unavailable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/trade-snapshots",
    response_model=TradeBacktestSnapshotListResponse,
    operation_id="list_trade_backtest_snapshots",
    description="List persisted trade-time backtest snapshots with optional filtering.",
)
def get_trade_backtest_snapshots(
    ticker: Optional[str] = Query(default=None),
    account_mode: Optional[Literal["paper", "live"]] = Query(default=None),
    client_order_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    engine: Engine = Depends(get_backtest_engine),
) -> TradeBacktestSnapshotListResponse:
    try:
        rows = list_trade_backtest_snapshots(
            ticker=ticker,
            account_mode=account_mode,
            client_order_id=client_order_id,
            limit=limit,
            engine=engine,
        )
        total = count_trade_backtest_snapshots(
            ticker=ticker,
            account_mode=account_mode,
            client_order_id=client_order_id,
            engine=engine,
        )
        return TradeBacktestSnapshotListResponse(
            items=[_snapshot_to_response(row) for row in rows],
            total=total,
        )
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        logger.exception("list_trade_snapshots_database_failed", extra={"ticker": ticker})
        raise HTTPException(status_code=503, detail="database_unavailable") from exc
