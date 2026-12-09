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
    TradeSignal,
    WatchlistRunnerUp,
)
from scripts.paper_trading.planner import (
    SignalParseError,
    build_order_plan,
    extract_screening_summary,
    parse_forseti_payload,
)

__all__ = [
    "ALPACA_PAPER_BASE_URL",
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
    "PaperAccount",
    "PaperOrder",
    "PaperPosition",
    "ScreeningSummary",
    "SignalParseError",
    "SkippedSignal",
    "SubmittedOrder",
    "TimeInForce",
    "TradeSignal",
    "UnsafeBrokerUrlError",
    "WatchlistRunnerUp",
    "build_order_plan",
    "extract_screening_summary",
    "is_xnys_trading_day",
    "parse_forseti_payload",
    "redact_public_text",
    "render_auto_markdown",
    "run_screen_and_trade",
    "validate_paper_base_url",
]
