"""Forseti API -> Alpaca Paper Trading (TradingView-connected) order bridge."""
from __future__ import annotations

from scripts.paper_trading.alpaca_client import (
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    AlpacaPaperClient,
    UnsafeBrokerUrlError,
    validate_paper_base_url,
)
from scripts.paper_trading.automation import (
    is_xnys_trading_day,
    redact_public_text,
    render_auto_markdown,
    run_screen_and_trade,
)
from scripts.paper_trading.forseti_client import ForsetiApiClient, ForsetiApiError
from scripts.paper_trading.models import (
    AccountMode,
    AccountSnapshot,
    AutoRunReport,
    BracketOrderPlan,
    CriticSummary,
    ExecutionItemResult,
    ExecutionReport,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    ScreeningSummary,
    SkippedSignal,
    SubmittedOrder,
    TimeInForce,
    TradeBacktestSnapshotSummary,
    TradeSignal,
    WatchlistRunnerUp,
    sanitize_snapshot_payload,
)
from scripts.paper_trading.planner import (
    SignalParseError,
    build_order_plan,
    extract_screening_summary,
    parse_forseti_payload,
)
from scripts.paper_trading.runner import (
    ForsetiBacktestClient,
    default_pending_snapshot_dir,
)

__all__ = [
    "ALPACA_PAPER_BASE_URL",
    "AccountMode",
    "AccountSnapshot",
    "AlpacaApiError",
    "AlpacaCredentials",
    "AlpacaPaperClient",
    "AutoRunReport",
    "BracketOrderPlan",
    "CriticSummary",
    "ExecutionItemResult",
    "ExecutionReport",
    "ForsetiApiClient",
    "ForsetiApiError",
    "ForsetiBacktestClient",
    "PaperAccount",
    "PaperOrder",
    "PaperPosition",
    "ScreeningSummary",
    "SignalParseError",
    "SkippedSignal",
    "SubmittedOrder",
    "TimeInForce",
    "TradeBacktestSnapshotSummary",
    "TradeSignal",
    "UnsafeBrokerUrlError",
    "WatchlistRunnerUp",
    "build_order_plan",
    "default_pending_snapshot_dir",
    "extract_screening_summary",
    "is_xnys_trading_day",
    "parse_forseti_payload",
    "redact_public_text",
    "render_auto_markdown",
    "run_screen_and_trade",
    "sanitize_snapshot_payload",
    "validate_paper_base_url",
]
