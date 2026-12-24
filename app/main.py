import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Path, Query
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import select

from agents.orchestration.workflow import GoogleWorkflowError
from app.api.backtests import router as backtests_router
from app.db.models import MacroDaily
from app.db.repository import get_latest_eur_usd, get_latest_macro_daily, list_active_securities
from app.db.session import dispose_engines, get_engine, get_session
from app.schemas.analyze import AnalysisTrace, AnalyzeRequest, AnalyzeResponse, EvidenceBlock
from app.schemas.screening import ScreeningResponse
from app.schemas.diagnostics import UniverseDiagnosticsResponse
from app.schemas.ticker import TickerProfileResponse
from app.schemas.universe import UniverseItem, UniverseResponse
from app.services.analyzer import validate_and_normalize_ticker
from app.services.pipeline import (
    PipelineOverrideNotAllowedError,
    log_pipeline_override,
    override_warning,
    select_pipeline,
)
from app.services.screening import run_screening
from app.services.redaction import redact
from app.services.time_stop import TimeStopCalculationError
from app.services.universe_diagnostics import build_universe_diagnostics
from app.services.ticker_profile import build_ticker_profile
from app.services.cost_model import check_pricing_coverage
from app.settings import get_settings, validate_runtime_settings
from app.observability.events import log_analysis_completed
from app.observability.logging import configure_logging
from app.observability.tracing import (
    SessionContextMiddleware,
    analysis_span,
    configure_tracing,
    shutdown_tracing,
    set_analysis_span_attributes,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        configure_logging()
        validate_runtime_settings(get_settings())
        check_pricing_coverage(get_settings())
        yield
    finally:
        shutdown_tracing()
        dispose_engines()


app = FastAPI(title="Forseti API", lifespan=lifespan)
# Register SessionContextMiddleware BEFORE configure_tracing(app) so OpenTelemetryMiddleware wraps outside it.
app.add_middleware(SessionContextMiddleware)
configure_tracing(app)
app.include_router(backtests_router)


def _parse_database_url(url: str) -> Optional[dict]:
    if not url:
        return None
    parsed = make_url(url)
    return {
        "scheme": parsed.drivername,
        "username": parsed.username,
        "password": parsed.password,
        "host": parsed.query.get("host") or parsed.host,
        "port": parsed.port,
        "path": parsed.database,
    }


def _check_database_connectivity(db_url: str) -> dict:
    connection_info = {}
    try:
        connection_info = _parse_database_url(db_url) or {}
        with get_engine(db_url).connect() as connection:
            connection.execute(text("SELECT 1"))
        status, detail = "ok", "ok"
    except Exception:
        logger.exception("Database health check failed")
        status, detail = "unreachable", "Database connection failed; see server logs"
    return {"status": status, "detail": detail,
            "host": connection_info.get("host"), "port": connection_info.get("port")}


@app.get("/")
def read_root():
    return {"message": "Welcome to Forseti API!"}


@app.get("/healthz")
@app.get("/health")
def healthz():
    """Health endpoint that checks application and DB connectivity."""
    db_url = os.getenv("DATABASE_URL") or get_settings().DATABASE_URL
    database = _check_database_connectivity(db_url)
    if get_settings().APP_ENV == "cloud":
        return {"app": "ok", "db": database["status"]}
    return {"app": "ok", "db": database}


@app.get("/livez")
@app.get("/live")
def livez():
    """Liveness and startup probe independent of the database."""
    return {"app": "ok"}


def get_analysis_engine():
    return get_engine()


def get_pipeline_override_allowed() -> bool:
    return get_settings().ALLOW_PIPELINE_OVERRIDE


def validated_symbol(symbol: str = Path(...)) -> str:
    try:
        return validate_and_normalize_ticker(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _execute_analyze(
    request: AnalyzeRequest,
    *,
    include_trace: bool,
    pipeline: Optional[Literal["linear", "agentic"]],
    engine: Any,
    override_allowed: bool,
) -> AnalyzeResponse:
    from agents.config import load_agent_config

    agent_config = load_agent_config()
    pipeline_mode = pipeline or agent_config.pipeline_mode
    selected_pipeline = select_pipeline(
        pipeline,
        agent_config,
        override_allowed=override_allowed,
        engine=engine,
    )
    with analysis_span():
        response = selected_pipeline.analyze(request)
        warning = override_warning(pipeline)
        if warning is not None:
            response.warnings.append(warning)
            log_pipeline_override(request.ticker, pipeline)
        settings = get_settings()
        agent_modes = {
            "fundamental": settings.FUNDAMENTAL_AGENT_MODE,
            "technical": settings.TECHNICAL_AGENT_MODE,
            "critic": settings.CRITIC_MODE,
        }
        set_analysis_span_attributes(
            response=response,
            pipeline=pipeline_mode,
            fundamental_mode=agent_modes["fundamental"],
            technical_mode=agent_modes["technical"],
            critic_mode=agent_modes["critic"],
        )
        log_analysis_completed(
            response,
            pipeline=pipeline_mode,
            agent_modes=agent_modes,
        )
        if not include_trace:
            response.trace = None
        return response


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    operation_id="analyze_ticker",
    description=(
        "Analyze a ticker symbol using Forseti's rules and optional agentic pipeline, "
        "returning decision, risk levels, confidence, reasons, and warnings."
    ),
)
def analyze(
    request: AnalyzeRequest,
    include_trace: bool = Query(default=False),
    pipeline: Optional[Literal["linear", "agentic"]] = Query(default=None),
    engine=Depends(get_analysis_engine),
    override_allowed: bool = Depends(get_pipeline_override_allowed),
):
    try:
        return _execute_analyze(
            request,
            include_trace=include_trace,
            pipeline=pipeline,
            engine=engine,
            override_allowed=override_allowed,
        )
    except PipelineOverrideNotAllowedError as exc:
        raise HTTPException(status_code=403, detail="pipeline_override_disabled") from exc
    except GoogleWorkflowError as exc:
        raise HTTPException(status_code=502, detail=f"google_workflow_failed: {redact(str(exc))}") from exc
    except TimeStopCalculationError as exc:
        logger.exception("analyze_time_stop_failed", extra={"ticker": request.ticker})
        raise HTTPException(status_code=503, detail="time_stop_calculation_failed") from exc
    except SQLAlchemyError as exc:
        logger.exception("analyze_database_failed", extra={"ticker": request.ticker})
        raise HTTPException(status_code=503, detail="database_unavailable") from exc
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get(
    "/screening",
    response_model=ScreeningResponse,
    operation_id="run_screening",
    description="Screen all active universe securities and return ranked trade, watchlist, and no_trade summaries.",
)
def read_screening(
    verbose: bool = Query(default=False),
    account_size_eur: Optional[float] = Query(default=None, gt=0),
    risk_percentage: Optional[float] = Query(default=None, gt=0, le=1),
    max_position_size_eur: Optional[float] = Query(default=None, gt=0),
    engine=Depends(get_analysis_engine),
):
    return run_screening(
        engine=engine,
        verbose=verbose,
        account_size_eur=account_size_eur,
        risk_percentage=risk_percentage,
        max_position_size_eur=max_position_size_eur,
    )


@app.get("/macro/latest")
def read_latest_macro(engine=Depends(get_analysis_engine)):
    macro_row = get_latest_macro_daily(engine=engine)
    eur_usd = get_latest_eur_usd(engine=engine)
    if macro_row is None and eur_usd is None:
        raise HTTPException(status_code=404, detail="macro_daily_not_found")

    obs_date = macro_row.obs_date if macro_row is not None else None
    if obs_date is None and eur_usd is not None:
        stmt = (
            select(MacroDaily)
            .where(MacroDaily.eur_usd.is_not(None))
            .order_by(MacroDaily.obs_date.desc())
            .limit(1)
        )
        with get_session(engine) as session:
            fx_row = session.exec(stmt).first()
            obs_date = fx_row.obs_date if fx_row is not None else None

    return {
        "obs_date": obs_date.isoformat() if obs_date is not None else None,
        "vix": float(macro_row.vix) if macro_row is not None and macro_row.vix is not None else None,
        "eur_usd": float(eur_usd) if eur_usd is not None else None,
    }


@app.get(
    "/universe",
    response_model=UniverseResponse,
    operation_id="list_universe",
    description="List active supported universe tickers with names, exchanges, and sector tags ordered by ticker.",
)
def list_universe(engine=Depends(get_analysis_engine)) -> UniverseResponse:
    securities = list_active_securities(engine=engine)
    items = [
        UniverseItem(
            ticker=security.ticker,
            name=security.name,
            exchange=security.exchange,
            sector_tag=security.sector_tag,
        )
        for security in securities
    ]
    return UniverseResponse(universe_size=len(items), items=items)


@app.get("/diagnostics/universe", response_model=UniverseDiagnosticsResponse)
def read_universe_diagnostics(engine=Depends(get_analysis_engine)):
    return build_universe_diagnostics(engine=engine)


@app.get(
    "/runs/{run_id}",
    response_model=AnalysisTrace,
    operation_id="get_run",
    description="Retrieve the persisted execution trace, agent step outputs, token usage, and cost breakdown for a run ID.",
)
def read_run(run_id: str, engine=Depends(get_analysis_engine)):
    from agents.orchestration.workflow import load_trace

    trace = load_trace(run_id, engine=engine)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"agent_run_not_found: {run_id}")
    return trace


@app.get(
    "/ticker/{symbol}/evidence",
    response_model=EvidenceBlock,
    operation_id="get_ticker_evidence",
    description=(
        "Retrieve RAG-synthesized bullish drivers, bearish risks, catalysts, "
        "news alignment, and red flags for a ticker."
    ),
)
def ticker_evidence(symbol: str = Depends(validated_symbol), engine=Depends(get_analysis_engine)):
    """Return evidence-backed analysis for *symbol* from the RAG layer."""
    from app.rag.evidence import build_evidence
    from app.rag.synthesis import SynthesisOutput

    try:
        output: SynthesisOutput = build_evidence(ticker=symbol, engine=engine)
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        logger.exception("ticker_evidence_database_failed", extra={"ticker": symbol})
        raise HTTPException(status_code=503, detail="database_unavailable") from exc
    except Exception as exc:
        logger.exception("ticker_evidence_failed", extra={"ticker": symbol})
        raise HTTPException(status_code=502, detail="evidence_synthesis_unavailable") from exc
    return EvidenceBlock(
        bullish_drivers=[{"claim": item.claim, "chunk_ids": item.chunk_ids} for item in output.bullish_drivers],
        bearish_risks=[{"claim": item.claim, "chunk_ids": item.chunk_ids} for item in output.bearish_risks],
        catalysts=[{"claim": item.claim, "chunk_ids": item.chunk_ids} for item in output.catalysts],
        news_alignment=output.news_alignment,
        red_flags=[{"claim": item.claim, "chunk_ids": item.chunk_ids} for item in output.red_flags],
        chunk_count=output.chunk_count,
        status=output.status,
    )


@app.get(
    "/ticker/{symbol}",
    response_model=TickerProfileResponse,
    operation_id="get_ticker",
    description=(
        "Fetch stored market profile, latest price bar, data freshness, "
        "technicals, fundamentals, and next earnings date for a ticker."
    ),
)
def read_ticker_profile(symbol: str = Depends(validated_symbol), engine=Depends(get_analysis_engine)):
    profile = build_ticker_profile(symbol, engine=engine)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"ticker_not_found: {symbol}")
    return profile
