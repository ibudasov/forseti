"""Offline unit and acceptance tests for Issue #353: bound Stage 2 POST /analyze fan-out."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from app.schemas.backtest import BacktestStrategyConfig
from scripts.paper_trading import (
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    BracketOrderPlan,
    DEFAULT_MAX_ANALYZE_CANDIDATES,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    SkippedSignal,
    SubmittedOrder,
    UnsafeBrokerUrlError,
    redact_public_text,
    render_auto_markdown,
    run_screen_and_trade,
    sanitize_snapshot_payload,
    to_backtest_strategy_config_dict,
    validate_paper_base_url,
)
from scripts.paper_trading import __main__ as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]

_ENV_VARS_TO_CLEAR = (
    "FORSETI_API_BASE_URL",
    "FORSETI_API_BEARER_TOKEN",
    "FORSETI_API_ID_TOKEN",
    "ALPACA_PAPER_API_KEY",
    "ALPACA_PAPER_API_SECRET",
    "ALPACA_PAPER_BASE_URL",
    "PAPER_MAX_PORTFOLIO_HEAT_PCT",
    "PAPER_MAX_POSITIONS_PER_SECTOR",
    "PAPER_MAX_SECTOR_HEAT_PCT",
    "PAPER_MAX_OPEN_POSITIONS",
    "PAPER_SLOT_RANKING",
    "PAPER_DRAWDOWN_THROTTLE_PCT",
    "PAPER_DRAWDOWN_THROTTLE_USD",
    "PAPER_DRAWDOWN_THROTTLE_MODE",
    "PAPER_DRAWDOWN_RISK_MULTIPLIER",
    "PAPER_UNBRACKETED_STOP_FALLBACK_PCT",
    "PAPER_PHASE1_DRAWDOWN_CAP_EUR",
    "PAPER_EQUITY_HWM_USD",
    "PAPER_EQUITY_HWM_FILE",
    "PAPER_ENABLE_312_RANKING",
    "PAPER_ENABLE_312_HAIRCUT",
    "PAPER_MAX_ANALYZE_CANDIDATES",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var_name in _ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(var_name, raising=False)


def _stage1_item(
    ticker: str,
    *,
    sector_tag: str | None = "ai",
    risk_reward: float | None = 2.0,
    confidence: float | None = 0.80,
    ranking_score: float | None = None,
    entry_range: list[float] | None = None,
    stop_loss: float | None = 95.0,
    take_profit: list[float] | None = None,
    position_size_eur: float | None = 500.0,
    omit_levels: bool = False,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "ticker": ticker,
        "status": "ok",
        "decision": "trade",
        "warnings": [],
    }
    if sector_tag is not None:
        item["sector_tag"] = sector_tag
    if risk_reward is not None:
        item["risk_reward"] = risk_reward
    if confidence is not None:
        item["confidence"] = confidence
    if ranking_score is not None:
        item["ranking_score"] = ranking_score
    if not omit_levels:
        item["entry_range"] = entry_range or [99.0, 100.0]
        if stop_loss is not None:
            item["stop_loss"] = stop_loss
        item["take_profit"] = take_profit or [110.0, 115.0]
        if position_size_eur is not None:
            item["position_size_eur"] = position_size_eur
    return item


def _stage2_trade(
    ticker: str,
    *,
    sector_tag: str = "ai",
    risk_reward: float = 2.0,
    confidence: float = 0.85,
    decision: str = "trade",
    critic_verdict: str = "accept",
    critic_penalty: float = 0.0,
    proposed_decision: str = "trade",
) -> dict[str, Any]:
    if decision != "trade":
        return {
            "ticker": ticker,
            "sector_tag": sector_tag,
            "decision": decision,
            "confidence": confidence,
            "warnings": [],
            "trace_id": f"trace-{ticker.lower()}",
        }
    return {
        "ticker": ticker,
        "sector_tag": sector_tag,
        "decision": "trade",
        "entry_range": [99.0, 100.0],
        "stop_loss": 95.0,
        "take_profit": [110.0, 115.0],
        "risk_reward": risk_reward,
        "position_size_eur": 500.0,
        "confidence": confidence,
        "warnings": [],
        "trace_id": f"trace-{ticker.lower()}",
        "critic_effect": {
            "status": "completed",
            "verdict": critic_verdict,
            "applied_confidence_penalty": critic_penalty,
            "decision_changed": False,
            "proposed_decision": proposed_decision,
        },
    }


class _FakeForseti:
    """Offline ForsetiReader stub recording screen, analyze, and universe calls."""

    def __init__(
        self,
        *,
        screening_items: list[dict[str, Any]],
        analyze_by_ticker: dict[str, dict[str, Any]] | None = None,
        universe_items: list[dict[str, Any]] | None = None,
        fail_universe: bool = False,
    ) -> None:
        self.screening_payload: dict[str, Any] = {
            "generated_at": "2026-12-09T00:15:00Z",
            "engine_version": "v1.rules.0",
            "items": screening_items,
        }
        self.analyze_by_ticker = analyze_by_ticker or {}
        self.universe_items = universe_items
        self.fail_universe = fail_universe
        self.screen_calls = 0
        self.analyze_calls: list[str] = []
        self.universe_calls = 0

    def screen_universe(
        self,
        *,
        verbose: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]:
        self.screen_calls += 1
        return self.screening_payload

    def analyze_ticker(
        self,
        ticker: str,
        *,
        pipeline: str | None = None,
        include_trace: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]:
        self.analyze_calls.append(ticker)
        if ticker in self.analyze_by_ticker:
            return self.analyze_by_ticker[ticker]
        return _stage2_trade(ticker)

    def list_universe(self) -> dict[str, Any]:
        self.universe_calls += 1
        if self.fail_universe:
            raise httpx.ConnectError("https://forseti-secret.a.run.app unavailable")
        return {"universe_size": len(self.universe_items or []), "items": list(self.universe_items or [])}


class _FakeBroker:
    """Offline PaperBroker stub with configurable positions, orders, and error injection."""

    def __init__(
        self,
        *,
        equity: str = "100000.00",
        buying_power: str | None = None,
        last_equity: str | None = None,
        positions: list[PaperPosition] | None = None,
        orders: list[PaperOrder] | None = None,
        error_on_account: Exception | None = None,
        max_account_errors: int | None = None,
    ) -> None:
        bp = Decimal(buying_power or equity)
        eq = Decimal(equity)
        self.account = PaperAccount(
            account_number="PA3SECRET01",
            status="ACTIVE",
            currency="USD",
            buying_power=bp,
            cash=bp,
            equity=eq,
            portfolio_value=eq,
            last_equity=Decimal(last_equity) if last_equity is not None else None,
            trading_blocked=False,
            account_blocked=False,
        )
        self.positions = list(positions or [])
        self.orders = list(orders or [])
        self.error_on_account = error_on_account
        self.max_account_errors = max_account_errors
        self.account_calls = 0
        self.submitted_plans: list[BracketOrderPlan] = []

    def get_account(self) -> PaperAccount:
        self.account_calls += 1
        if self.error_on_account is not None and (
            self.max_account_errors is None or self.account_calls <= self.max_account_errors
        ):
            raise self.error_on_account
        return self.account

    def list_open_positions(self) -> list[PaperPosition]:
        return list(self.positions)

    def list_open_orders(self) -> list[PaperOrder]:
        return list(self.orders)

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        self.submitted_plans.append(plan)
        return SubmittedOrder(
            order_id=f"ord-{len(self.submitted_plans)}",
            client_order_id=plan.client_order_id,
            symbol=plan.symbol,
            status="accepted",
            qty=str(plan.qty),
            limit_price=f"{plan.limit_price:.2f}",
            leg_count=2,
        )


def _pos(symbol: str, *, qty: str = "5", price: str = "100.00") -> PaperPosition:
    q = Decimal(qty)
    p = Decimal(price)
    return PaperPosition(
        symbol=symbol,
        qty=q,
        side="long",
        avg_entry_price=p,
        current_price=p,
        market_value=q * p,
        unrealized_pl=Decimal("0"),
    )


def _order(
    symbol: str,
    *,
    order_id: str = "ord-1",
    side: str = "buy",
    order_type: str = "limit",
    limit_price: str | None = "100.00",
    stop_price: str | None = None,
) -> PaperOrder:
    return PaperOrder(
        order_id=order_id,
        client_order_id=f"forseti-{symbol.lower()}-1",
        symbol=symbol,
        side=side,
        order_type=order_type,
        qty="5",
        status="new",
        time_in_force="gtc",
        limit_price=limit_price,
        stop_price=stop_price,
    )


def _build_25_ranking_items() -> list[dict[str, Any]]:
    sectors = ("ai", "defence", "nuclear", "space", "robotics")
    items: list[dict[str, Any]] = []
    # Craft distinct rr, conf, rr*conf, ticker, input_order, and ranking_score rankings.
    for idx in range(25):
        ticker = f"T{25 - idx:02d}"
        rr = round(1.5 + ((idx * 7) % 25) * 0.12, 2)
        conf = round(0.55 + ((idx * 11) % 25) * 0.015, 3)
        rs_score = round(0.10 + ((idx * 13) % 25) * 0.035, 4)
        items.append(
            _stage1_item(
                ticker,
                sector_tag=sectors[idx % len(sectors)],
                risk_reward=rr,
                confidence=conf,
                ranking_score=rs_score,
            )
        )
    return items


def _expected_ranked_tickers(items: list[dict[str, Any]], mode: str) -> list[str]:
    if mode == "input_order":
        return [item["ticker"] for item in items]
    if mode == "ticker_asc":
        return sorted(item["ticker"] for item in items)

    def _key(item: dict[str, Any]) -> tuple[Decimal, Decimal, Decimal, str]:
        rr = Decimal(str(item["risk_reward"]))
        conf = Decimal(str(item["confidence"]))
        rs = Decimal(str(item["ranking_score"]))
        if mode == "confidence_desc":
            return (-conf, -rr, Decimal("0"), item["ticker"])
        if mode == "risk_reward_desc":
            return (-rr, -conf, Decimal("0"), item["ticker"])
        if mode == "cross_sectional_rs":
            return (-rs, -rr, -conf, item["ticker"])
        return (-(rr * conf), -rr, -conf, item["ticker"])

    return [item["ticker"] for item in sorted(items, key=_key)]


# ---------------------------------------------------------------------------
# (a) 25 Stage 1 trade candidates capped deterministically across ranking modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slot_ranking", "cap"),
    [
        ("risk_reward_x_confidence", 12),
        ("risk_reward_x_confidence", 5),
        ("confidence_desc", 12),
        ("risk_reward_desc", 12),
        ("ticker_asc", 12),
        ("input_order", 12),
        ("cross_sectional_rs", 12),
    ],
)
def test_stage1_25_candidates_capped_deterministically_by_slot_ranking(
    slot_ranking: str,
    cap: int,
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_env(monkeypatch)
    items = _build_25_ranking_items()
    expected_order = _expected_ranked_tickers(items, slot_ranking)
    expected_selected = expected_order[:cap]
    expected_truncated = expected_order[cap:]

    forseti = _FakeForseti(screening_items=items)
    cfg = PortfolioRiskConfig(
        max_open_positions=None,
        max_positions_per_sector=None,
        max_portfolio_heat_pct=None,
        drawdown_throttle_pct=None,
        slot_ranking=slot_ranking,  # type: ignore[arg-type]
        max_analyze_candidates=cap,
    )
    assert cfg.uses_312_ranking is (slot_ranking == "cross_sectional_rs")

    report = run_screen_and_trade(
        forseti=forseti,
        broker=None,
        execute=False,
        risk_config=cfg,
    )

    assert forseti.analyze_calls == expected_selected
    assert report.max_analyze_candidates == cap
    assert report.stage2_analyzed_count == cap
    assert report.stage2_skipped_pre_analyze_count == len(expected_truncated)
    assert [s.ticker for s in report.pre_analyze_skips] == expected_truncated
    assert all(s.reason == "analyze_cap_reached" and not s.is_error for s in report.pre_analyze_skips)
    assert all(slot_ranking in s.detail and f"top-{cap}" in s.detail for s in report.pre_analyze_skips)


def test_312_gate_controls_whether_stage1_ranking_score_overrides_rr_x_conf(
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_env(monkeypatch)
    # AAA has high rr*conf (3.0*0.9=2.7) but low #312 ranking_score (0.10).
    # ZZZ has lower rr*conf (1.6*0.6=0.96) but top #312 ranking_score (0.99).
    items = [
        _stage1_item("AAA", risk_reward=3.0, confidence=0.90, ranking_score=0.10),
        _stage1_item("ZZZ", risk_reward=1.6, confidence=0.60, ranking_score=0.99),
    ]

    # Gate OFF: uses_312_ranking=False -> ignores ranking_score -> AAA wins
    cfg_off = PortfolioRiskConfig(
        slot_ranking="risk_reward_x_confidence",
        enable_312_ranking=False,
        max_analyze_candidates=1,
    )
    assert cfg_off.uses_312_ranking is False
    forseti_off = _FakeForseti(screening_items=items)
    report_off = run_screen_and_trade(forseti=forseti_off, broker=None, execute=False, risk_config=cfg_off)
    assert forseti_off.analyze_calls == ["AAA"]
    assert [s.ticker for s in report_off.pre_analyze_skips] == ["ZZZ"]

    # Gate ON via enable_312_ranking=True -> uses ranking_score -> ZZZ wins
    cfg_on = PortfolioRiskConfig(
        slot_ranking="risk_reward_x_confidence",
        enable_312_ranking=True,
        max_analyze_candidates=1,
    )
    assert cfg_on.uses_312_ranking is True
    forseti_on = _FakeForseti(screening_items=items)
    report_on = run_screen_and_trade(forseti=forseti_on, broker=None, execute=False, risk_config=cfg_on)
    assert forseti_on.analyze_calls == ["ZZZ"]
    assert [s.ticker for s in report_on.pre_analyze_skips] == ["AAA"]


def test_stage1_ranking_tolerates_omitted_optional_fields(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    # DERIVED omits risk_reward, computed from (130 - 100) / (100 - 90) = 3.0; 3.0 * 0.8 = 2.4
    # NONEA/NONEB omit levels, risk_reward, and confidence -> fall back to 0, tie-broken by ticker asc
    items = [
        _stage1_item("NONEB", risk_reward=None, confidence=None, omit_levels=True),
        _stage1_item("NONEA", risk_reward=None, confidence=None, omit_levels=True),
        _stage1_item(
            "DERIVED",
            risk_reward=None,
            confidence=0.80,
            entry_range=[98.0, 100.0],
            stop_loss=90.0,
            take_profit=[130.0, 140.0],
        ),
    ]
    forseti = _FakeForseti(screening_items=items)
    cfg = PortfolioRiskConfig(max_analyze_candidates=2, slot_ranking="risk_reward_x_confidence")
    report = run_screen_and_trade(forseti=forseti, broker=None, execute=False, risk_config=cfg)

    assert forseti.analyze_calls == ["DERIVED", "NONEA"]
    assert [(s.ticker, s.reason) for s in report.pre_analyze_skips] == [("NONEB", "analyze_cap_reached")]


# ---------------------------------------------------------------------------
# (b) Stage 2 downgrades rolling cleanly into buffered runner-up candidates
# ---------------------------------------------------------------------------


def test_stage2_downgrades_roll_into_buffered_runner_ups_6_of_12(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    sectors = ("ai", "defence", "nuclear", "space", "robotics", "quantum")
    items = [
        _stage1_item(
            f"T{idx:02d}",
            sector_tag=sectors[idx % len(sectors)],
            risk_reward=3.5 - (idx * 0.1),
            confidence=0.90,
        )
        for idx in range(1, 16)
    ]
    analyze_map: dict[str, dict[str, Any]] = {
        "T01": _stage2_trade("T01", decision="watchlist"),
        "T02": _stage2_trade("T02", decision="watchlist"),
        "T03": _stage2_trade("T03", decision="no_trade"),
        "T04": _stage2_trade("T04", decision="no_trade"),
        "T05": _stage2_trade("T05", critic_verdict="revise", proposed_decision="watchlist"),
        "T06": _stage2_trade("T06", critic_verdict="revise", proposed_decision="watchlist"),
    }
    for idx in range(7, 16):
        ticker = f"T{idx:02d}"
        analyze_map[ticker] = _stage2_trade(
            ticker,
            sector_tag=sectors[idx % len(sectors)],
            risk_reward=3.5 - (idx * 0.1),
            confidence=0.90,
        )

    forseti = _FakeForseti(screening_items=items, analyze_by_ticker=analyze_map)
    broker = _FakeBroker(equity="100000.00")
    cfg = PortfolioRiskConfig(
        max_open_positions=6,
        max_positions_per_sector=2,
        max_portfolio_heat_pct=Decimal("0.20"),
        max_analyze_candidates=12,
    )

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=True,
        require_clean_critic=True,
        risk_config=cfg,
    )

    assert forseti.analyze_calls == [f"T{idx:02d}" for idx in range(1, 13)]
    assert report.stage2_analyzed_count == 12
    assert report.stage2_skipped_pre_analyze_count == 3
    assert [s.ticker for s in report.pre_analyze_skips] == ["T13", "T14", "T15"]
    assert [p.symbol for p in broker.submitted_plans] == ["T07", "T08", "T09", "T10", "T11", "T12"]
    assert report.portfolio_risk_after is not None
    assert report.portfolio_risk_after.active_slots_count == 6


def test_stage2_downgrades_roll_into_buffered_runner_ups_2_of_4(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    items = [
        _stage1_item(f"C{idx}", sector_tag=f"sec{idx}", risk_reward=3.0 - (idx * 0.2), confidence=0.85)
        for idx in range(1, 8)
    ]
    analyze_map = {
        "C1": _stage2_trade("C1", decision="watchlist"),
        "C2": _stage2_trade("C2", critic_verdict="revise", proposed_decision="watchlist"),
        "C3": _stage2_trade("C3", sector_tag="sec3", risk_reward=2.6, confidence=0.85),
        "C4": _stage2_trade("C4", sector_tag="sec4", risk_reward=2.4, confidence=0.85),
    }
    forseti = _FakeForseti(screening_items=items, analyze_by_ticker=analyze_map)
    broker = _FakeBroker(equity="100000.00")
    cfg = PortfolioRiskConfig(
        max_open_positions=2,
        max_positions_per_sector=2,
        max_portfolio_heat_pct=Decimal("0.20"),
        max_analyze_candidates=4,
    )

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=True,
        require_clean_critic=True,
        risk_config=cfg,
    )

    assert forseti.analyze_calls == ["C1", "C2", "C3", "C4"]
    assert [p.symbol for p in broker.submitted_plans] == ["C3", "C4"]
    assert [(s.ticker, s.reason) for s in report.pre_analyze_skips] == [
        ("C5", "analyze_cap_reached"),
        ("C6", "analyze_cap_reached"),
        ("C7", "analyze_cap_reached"),
    ]


# ---------------------------------------------------------------------------
# (c) Pre-analyze eligibility skips saving POST /analyze calls & early returns
# ---------------------------------------------------------------------------


def test_pre_analyze_skips_when_all_6_portfolio_slots_are_full(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    positions = [_pos("P1"), _pos("P2"), _pos("P3"), _pos("P4")]
    # P1 has a protective sell stop (must NOT count as an entry slot); E1, E2 are open buy orders -> 6 slots total.
    orders = [
        _order("P1", order_id="sl-p1", side="sell", order_type="stop", limit_price=None, stop_price="95.00"),
        _order("E1", order_id="ent-e1", side="buy"),
        _order("E2", order_id="ent-e2", side="buy"),
    ]
    broker = _FakeBroker(positions=positions, orders=orders)
    items = [_stage1_item(f"NEW{i}", sector_tag="nuclear") for i in range(1, 5)]
    forseti = _FakeForseti(screening_items=items)
    cfg = PortfolioRiskConfig(max_open_positions=6, max_positions_per_sector=2)

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=False,
        risk_config=cfg,
        sector_by_ticker={"P1": "ai", "P2": "ai", "P3": "defence", "P4": "defence", "E1": "space", "E2": "robotics"},
    )

    assert forseti.analyze_calls == []
    assert report.stage2_analyzed_count == 0
    assert report.stage2_skipped_pre_analyze_count == 4
    assert [(s.ticker, s.reason) for s in report.pre_analyze_skips] == [
        ("NEW1", "max_open_positions_pre_analyze"),
        ("NEW2", "max_open_positions_pre_analyze"),
        ("NEW3", "max_open_positions_pre_analyze"),
        ("NEW4", "max_open_positions_pre_analyze"),
    ]
    assert report.execution_report is not None
    assert report.execution_report.results == ()


def test_pre_analyze_sector_cap_skips_full_2_of_2_but_allows_partial_1_of_2(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    # AI has 2/2 (via universe fallback for POS2), nuclear has 1/2 (POS3)
    positions = [_pos("POS1"), _pos("POS2"), _pos("POS3")]
    broker = _FakeBroker(positions=positions)
    items = [
        _stage1_item("AIFULL", sector_tag="ai", risk_reward=3.0, confidence=0.90),
        _stage1_item("NUC1", sector_tag="nuclear", risk_reward=2.8, confidence=0.90),
        _stage1_item("NUC2", sector_tag="nuclear", risk_reward=2.5, confidence=0.85),
        _stage1_item("DEF1", sector_tag="defence", risk_reward=2.2, confidence=0.80),
    ]
    analyze_map = {
        "NUC1": _stage2_trade("NUC1", sector_tag="nuclear", decision="watchlist"),
        "NUC2": _stage2_trade("NUC2", sector_tag="nuclear", risk_reward=2.5),
        "DEF1": _stage2_trade("DEF1", sector_tag="defence", risk_reward=2.2),
    }
    forseti = _FakeForseti(
        screening_items=items,
        analyze_by_ticker=analyze_map,
        universe_items=[{"ticker": "POS2", "sector_tag": "ai"}, {"ticker": "POS3", "sector_tag": "nuclear"}],
    )
    cfg = PortfolioRiskConfig(max_open_positions=6, max_positions_per_sector=2)

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=True,
        risk_config=cfg,
        sector_by_ticker={"POS1": "ai"},
    )

    assert forseti.universe_calls == 1
    assert forseti.analyze_calls == ["NUC1", "NUC2", "DEF1"]
    assert [(s.ticker, s.reason) for s in report.pre_analyze_skips] == [("AIFULL", "sector_cap_pre_analyze")]
    assert [p.symbol for p in broker.submitted_plans] == ["NUC2", "DEF1"]


def test_pre_analyze_duplicate_symbol_respects_allow_duplicate(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    broker = _FakeBroker(positions=[_pos("POSDUP")], orders=[_order("ORDDUP")])
    items = [
        _stage1_item("POSDUP", sector_tag="ai", risk_reward=3.0),
        _stage1_item("ORDDUP", sector_tag="defence", risk_reward=2.8),
        _stage1_item("BATCHDUP", sector_tag="nuclear", risk_reward=2.5),
        _stage1_item("BATCHDUP", sector_tag="nuclear", risk_reward=2.4),
    ]
    cfg = PortfolioRiskConfig(max_open_positions=6, max_positions_per_sector=2)

    forseti_no_dup = _FakeForseti(screening_items=items)
    report_no_dup = run_screen_and_trade(
        forseti=forseti_no_dup,
        broker=broker,
        execute=False,
        allow_duplicate=False,
        risk_config=cfg,
        sector_by_ticker={"POSDUP": "ai", "ORDDUP": "defence"},
    )
    assert forseti_no_dup.analyze_calls == ["BATCHDUP"]
    assert [(s.ticker, s.reason) for s in report_no_dup.pre_analyze_skips] == [
        ("POSDUP", "duplicate_symbol_pre_analyze"),
        ("ORDDUP", "duplicate_symbol_pre_analyze"),
        ("BATCHDUP", "duplicate_symbol_pre_analyze"),
    ]

    forseti_allow = _FakeForseti(screening_items=items[:2])
    report_allow = run_screen_and_trade(
        forseti=forseti_allow,
        broker=broker,
        execute=False,
        allow_duplicate=True,
        risk_config=cfg,
        sector_by_ticker={"POSDUP": "ai", "ORDDUP": "defence"},
    )
    assert forseti_allow.analyze_calls == ["POSDUP", "ORDDUP"]
    assert report_allow.pre_analyze_skips == ()


def test_pre_analyze_drawdown_halt_vs_scale_risk_and_readonly_hwm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    hwm_path = tmp_path / "hwm.json"
    initial_hwm = json.dumps({"peak_equity": "100000.00", "updated_at": "2026-12-01T00:00:00Z"})
    hwm_path.write_text(initial_hwm, encoding="utf-8")

    # Drawdown = (100k - 94k) / 100k = 6% >= 5% trigger
    broker = _FakeBroker(equity="94000.00")
    items = [_stage1_item("NVDA", sector_tag="ai"), _stage1_item("AMD", sector_tag="defence")]

    halt_cfg = PortfolioRiskConfig(
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="halt",
        hwm_state_path=hwm_path,
    )
    forseti_halt = _FakeForseti(screening_items=items)
    report_halt = run_screen_and_trade(forseti=forseti_halt, broker=broker, execute=False, risk_config=halt_cfg)
    assert forseti_halt.analyze_calls == []
    assert [(s.ticker, s.reason) for s in report_halt.pre_analyze_skips] == [
        ("NVDA", "drawdown_throttle_pre_analyze"),
        ("AMD", "drawdown_throttle_pre_analyze"),
    ]
    assert hwm_path.read_text(encoding="utf-8") == initial_hwm

    scale_cfg = PortfolioRiskConfig(
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="scale_risk",
        hwm_state_path=hwm_path,
    )
    forseti_scale = _FakeForseti(screening_items=items)
    report_scale = run_screen_and_trade(forseti=forseti_scale, broker=broker, execute=False, risk_config=scale_cfg)
    assert forseti_scale.analyze_calls == ["AMD", "NVDA"]
    assert report_scale.pre_analyze_skips == ()
    assert hwm_path.read_text(encoding="utf-8") == initial_hwm


def test_pre_analyze_precedence_and_broker_unavailable_graceful_degradation(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    # 1. Precedence: halt > duplicate > max_open_positions > sector_cap
    broker_full = _FakeBroker(
        equity="94000.00",
        last_equity="100000.00",
        positions=[_pos("DUP")],
        orders=[_order("E1")],
    )
    halt_dup_cfg = PortfolioRiskConfig(
        max_open_positions=2,
        max_positions_per_sector=1,
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="halt",
    )
    forseti_prec = _FakeForseti(screening_items=[_stage1_item("DUP", sector_tag="ai")])
    report_prec = run_screen_and_trade(
        forseti=forseti_prec,
        broker=broker_full,
        execute=False,
        risk_config=halt_dup_cfg,
        sector_by_ticker={"DUP": "ai", "E1": "defence"},
    )
    assert report_prec.pre_analyze_skips[0].reason == "drawdown_throttle_pre_analyze"

    # 2. Broker=None and transient AlpacaApiError during pre-analyze degrade gracefully & still cap 25 -> 12
    items = _build_25_ranking_items()
    forseti_none = _FakeForseti(screening_items=items)
    report_none = run_screen_and_trade(
        forseti=forseti_none,
        broker=None,
        execute=False,
        risk_config=PortfolioRiskConfig(max_analyze_candidates=12),
    )
    assert len(forseti_none.analyze_calls) == 12
    assert report_none.stage2_analyzed_count == 12
    assert report_none.stage2_skipped_pre_analyze_count == 13

    broken_broker = _FakeBroker(
        error_on_account=AlpacaApiError(
            "Forbidden https://forseti-secret.a.run.app Bearer tok-secret PK1234567890ABCDEF "
            "user@example.com 987654321012",
            status_code=503,
        ),
        max_account_errors=2,
    )
    forseti_deg = _FakeForseti(screening_items=items)
    report_deg = run_screen_and_trade(
        forseti=forseti_deg,
        broker=broken_broker,
        execute=False,
        risk_config=PortfolioRiskConfig(max_analyze_candidates=12),
    )
    assert len(forseti_deg.analyze_calls) == 12
    assert report_deg.stage2_analyzed_count == 12
    assert report_deg.stage2_skipped_pre_analyze_count == 13
    assert any("Pre-analyze broker state check skipped" in note for note in report_deg.notes)
    joined_notes = "\n".join(report_deg.notes)
    for leaked in ("forseti-secret.a.run.app", "tok-secret", "PK1234567890ABCDEF", "user@example.com", "987654321012"):
        assert leaked not in joined_notes
    assert "PA3SECRET01" not in json.dumps(report_deg.to_dict())
    assert "PA3SECRET01" not in render_auto_markdown(report_deg)


def test_early_returns_preserve_active_max_analyze_candidates(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    forseti = _FakeForseti(screening_items=[{"ticker": "LMT", "status": "ok", "decision": "no_trade"}])
    cfg = PortfolioRiskConfig(max_analyze_candidates=9)

    closed_report = run_screen_and_trade(
        forseti=forseti,
        broker=None,
        execute=False,
        trading_days_only=True,
        now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc),
        trading_day_checker=lambda _d: False,
        risk_config=cfg,
    )
    assert closed_report.trading_day_skipped is True
    assert closed_report.max_analyze_candidates == 9
    assert closed_report.stage2_analyzed_count == 0
    assert closed_report.stage2_skipped_pre_analyze_count == 0
    assert closed_report.pre_analyze_skips == ()

    zero_report = run_screen_and_trade(forseti=forseti, broker=None, execute=False, risk_config=cfg)
    assert zero_report.trading_day_skipped is False
    assert zero_report.max_analyze_candidates == 9
    assert zero_report.stage2_analyzed_count == 0
    assert zero_report.stage2_skipped_pre_analyze_count == 0
    assert zero_report.pre_analyze_skips == ()


# ---------------------------------------------------------------------------
# (d) Opt-out parity ('none' / None) & invalid values fail loudly before I/O
# ---------------------------------------------------------------------------


def test_config_and_opt_out_parity_for_max_analyze_candidates(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_env(monkeypatch)
    assert DEFAULT_MAX_ANALYZE_CANDIDATES == 12
    assert PortfolioRiskConfig.from_env().max_analyze_candidates == 12
    assert PortfolioRiskConfig.uncapped().max_analyze_candidates is None
    assert PortfolioRiskConfig(
        max_portfolio_heat_pct=None,
        max_positions_per_sector=None,
        max_open_positions=None,
        slot_ranking="input_order",
        drawdown_throttle_pct=None,
        max_analyze_candidates=12,
    ).has_active_governance is False

    for token in ("none", "NONE", "", "null", "off", "disabled"):
        monkeypatch.setenv("PAPER_MAX_ANALYZE_CANDIDATES", token)
        assert PortfolioRiskConfig.from_env().max_analyze_candidates is None

    monkeypatch.setenv("PAPER_MAX_ANALYZE_CANDIDATES", "7")
    assert PortfolioRiskConfig.from_env().max_analyze_candidates == 7

    for bad_env in ("0", "-1", "abc"):
        monkeypatch.setenv("PAPER_MAX_ANALYZE_CANDIDATES", bad_env)
        with pytest.raises(ValueError):
            PortfolioRiskConfig.from_env()

    for bad_direct in (0, -1, True):
        with pytest.raises(ValueError):
            PortfolioRiskConfig(max_analyze_candidates=bad_direct)

    # 25 candidates analyzed in full when opted out via None or CLI --max-analyze-candidates none
    _clear_env(monkeypatch)
    items = _build_25_ranking_items()
    forseti_none = _FakeForseti(screening_items=items)
    report_none = run_screen_and_trade(
        forseti=forseti_none,
        broker=None,
        execute=False,
        max_analyze_candidates=None,
    )
    assert len(forseti_none.analyze_calls) == 25
    assert report_none.max_analyze_candidates is None
    assert report_none.stage2_analyzed_count == 25
    assert report_none.stage2_skipped_pre_analyze_count == 0

    # CLI --max-analyze-candidates none parity
    analyze_cli_calls: list[str] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screening":
            return httpx.Response(200, json={"generated_at": "2026-12-09T00:15:00Z", "items": items})
        if request.url.path == "/analyze":
            ticker = json.loads(request.content.decode("utf-8"))["ticker"]
            analyze_cli_calls.append(ticker)
            return httpx.Response(200, json=_stage2_trade(ticker))
        return httpx.Response(404)

    original_forseti = cli_main.ForsetiApiClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(base_url, transport=httpx.MockTransport(forseti_handler), **kwargs),
    )
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")
    rc = cli_main.main([
        "--screen-and-analyze",
        "--skip-broker-check",
        "--max-analyze-candidates",
        "none",
        "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert len(analyze_cli_calls) == 25
    assert out["max_analyze_candidates"] is None
    assert out["stage2_analyzed_count"] == 25
    assert out["stage2_skipped_pre_analyze_count"] == 0


@pytest.mark.parametrize("bad_value", [0, -1])
def test_invalid_max_analyze_candidates_fails_before_io_in_automation(
    bad_value: int,
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_env(monkeypatch)
    forseti = _FakeForseti(screening_items=_build_25_ranking_items())
    broker = _FakeBroker()

    with pytest.raises(ValueError, match="max_analyze_candidates"):
        run_screen_and_trade(
            forseti=forseti,
            broker=broker,
            execute=False,
            max_analyze_candidates=bad_value,
        )
    assert forseti.screen_calls == 0
    assert forseti.analyze_calls == []
    assert broker.account_calls == 0


@pytest.mark.parametrize("bad_cli", ["0", "-1", "abc"])
def test_invalid_max_analyze_candidates_fails_before_io_in_cli(
    bad_cli: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_env(monkeypatch)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")
    http_calls = 0

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(500)

    original_forseti = cli_main.ForsetiApiClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(base_url, transport=httpx.MockTransport(fail_if_called), **kwargs),
    )

    rc = cli_main.main([
        "--screen-and-analyze",
        "--skip-broker-check",
        "--max-analyze-candidates",
        bad_cli,
    ])
    err = capsys.readouterr().err
    assert rc == 1
    assert "max_analyze_candidates" in err or "--max-analyze-candidates" in err
    assert http_calls == 0


# ---------------------------------------------------------------------------
# (e) JSON, Markdown, and Redaction parity
# ---------------------------------------------------------------------------


def test_json_markdown_and_redaction_for_pre_analyze_skips_and_counts(monkeypatch: pytest.MonkeyPatch):
    _clear_env(monkeypatch)
    items = [
        _stage1_item("DUP1", sector_tag="ai", risk_reward=3.0),
        _stage1_item("KEEP1", sector_tag="defence", risk_reward=2.8),
        _stage1_item("CAP1", sector_tag="nuclear", risk_reward=2.0),
    ]
    forseti = _FakeForseti(screening_items=items)
    broker = _FakeBroker(positions=[_pos("DUP1")])
    cfg = PortfolioRiskConfig(max_open_positions=6, max_positions_per_sector=2, max_analyze_candidates=1)

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=False,
        risk_config=cfg,
        sector_by_ticker={"DUP1": "ai"},
    )
    # Inject a custom note with sensitive strings to verify markdown + snapshot sanitization
    secret_skip = SkippedSignal(
        ticker="LEAK",
        reason="analyze_cap_reached",
        detail=(
            "Failed https://forseti-secret.a.run.app Bearer secret-tok "
            "PKABCDEFGHIJKLMNOP12 user@example.com projects/123456789012 id=987654321012"
        ),
    )
    assert redact_public_text(secret_skip.detail).count("[") >= 4

    payload = sanitize_snapshot_payload(report.to_dict())
    assert payload["max_analyze_candidates"] == 1
    assert payload["stage2_analyzed_count"] == 1
    assert payload["stage2_skipped_pre_analyze_count"] == 2
    assert [(entry["ticker"], entry["reason"]) for entry in payload["pre_analyze_skips"]] == [
        ("DUP1", "duplicate_symbol_pre_analyze"),
        ("CAP1", "analyze_cap_reached"),
    ]
    assert "PA3SECRET01" not in json.dumps(payload)

    md = render_auto_markdown(report)
    assert "stage2_analyzed_count=1" in md
    assert "stage2_skipped_pre_analyze_count=2" in md
    assert "(cap: `1`)" in md
    assert "### Pre-Stage-2 Skipped Candidates" in md
    assert "duplicate_symbol_pre_analyze" in md
    assert "analyze_cap_reached" in md
    assert "PA3SECRET01" not in md

    # Verify cap: `none` label and Markdown redaction of secret_skip
    uncapped_report = run_screen_and_trade(
        forseti=_FakeForseti(screening_items=[_stage1_item("KEEP1", sector_tag="defence")]),
        broker=None,
        execute=False,
        max_analyze_candidates=None,
    )
    uncapped_md = render_auto_markdown(uncapped_report)
    assert "(cap: `none`)" in uncapped_md

    from dataclasses import replace as dc_replace

    noisy_report = dc_replace(report, pre_analyze_skips=(secret_skip,))
    noisy_md = render_auto_markdown(noisy_report)
    noisy_dict = sanitize_snapshot_payload(secret_skip.to_dict())
    for forbidden in (
        "forseti-secret.a.run.app",
        "secret-tok",
        "PKABCDEFGHIJKLMNOP12",
        "user@example.com",
        "123456789012",
        "987654321012",
    ):
        assert forbidden not in json.dumps(noisy_dict)
        assert forbidden not in noisy_md


# ---------------------------------------------------------------------------
# (f) Boundary invariants
# ---------------------------------------------------------------------------


def test_boundary_invariants_ops_yml_paper_url_env_example_and_backtest_config():
    ops_path = REPO_ROOT / ".github/workflows/ops.yml"
    ops_text = ops_path.read_text(encoding="utf-8")
    ops_yaml = yaml.safe_load(ops_text)
    assert ops_yaml["jobs"]["paper_trade"]["timeout-minutes"] == 20
    for forbidden_312 in (
        "--enable-312-ranking",
        "--enable-312-haircut",
        "cross_sectional_rs",
        "PAPER_ENABLE_312_RANKING",
        "PAPER_ENABLE_312_HAIRCUT",
    ):
        assert forbidden_312 not in ops_text

    assert validate_paper_base_url("https://paper-api.alpaca.markets") == ALPACA_PAPER_BASE_URL
    with pytest.raises(UnsafeBrokerUrlError):
        validate_paper_base_url("https://api.alpaca.markets")

    env_example_path = REPO_ROOT / ".env.example"
    if env_example_path.exists():
        assert "PAPER_MAX_ANALYZE_CANDIDATES=12" in env_example_path.read_text(encoding="utf-8")

    paper_docs = (REPO_ROOT / "docs/paper-trading.md").read_text(encoding="utf-8")
    assert "PAPER_MAX_ANALYZE_CANDIDATES" in paper_docs
    assert "--max-analyze-candidates" in paper_docs
    makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "max_analyze_candidates" in makefile_text

    cfg = PortfolioRiskConfig(max_analyze_candidates=12)
    bt_dict = to_backtest_strategy_config_dict(cfg)
    assert bt_dict is not None
    assert "max_analyze_candidates" not in bt_dict
    validated = BacktestStrategyConfig.model_validate(bt_dict)
    assert validated.max_open_positions == 6


def test_forseti_api_client_retries_transient_timeout_and_504_but_not_404():
    from scripts.paper_trading.forseti_client import ForsetiApiClient, ForsetiApiError

    with pytest.raises(ValueError, match="max_retries"):
        ForsetiApiClient("https://forseti.local", max_retries=-1)
    with pytest.raises(ValueError, match="retry_backoff_seconds"):
        ForsetiApiClient("https://forseti.local", retry_backoff_seconds=-0.1)

    timeout_attempts = 0

    def flaky_timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        if timeout_attempts == 1:
            raise httpx.ReadTimeout("upstream Vertex stall")
        return httpx.Response(200, json={"ticker": "ABBV", "decision": "trade", "warnings": []})

    with ForsetiApiClient(
        "https://forseti-secret.a.run.app",
        retry_backoff_seconds=0.001,
        transport=httpx.MockTransport(flaky_timeout_handler),
    ) as client:
        recovered = client.analyze_ticker("ABBV", include_trace=True)
    assert recovered["ticker"] == "ABBV"
    assert timeout_attempts == 2

    gateway_attempts = 0

    def flaky_504_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal gateway_attempts
        gateway_attempts += 1
        if gateway_attempts == 1:
            return httpx.Response(504, text="Gateway Timeout")
        return httpx.Response(200, json={"ticker": "URI", "decision": "trade", "warnings": []})

    with ForsetiApiClient(
        "https://forseti-secret.a.run.app",
        transport=httpx.MockTransport(flaky_504_handler),
    ) as client_504:
        recovered_504 = client_504.analyze_ticker("URI", include_trace=True)
    assert recovered_504["ticker"] == "URI"
    assert gateway_attempts == 2

    not_found_attempts = 0

    def hard_404_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal not_found_attempts
        not_found_attempts += 1
        return httpx.Response(404, json={"detail": "ticker_not_found: ZZZZ"})

    with ForsetiApiClient(
        "https://forseti.local",
        transport=httpx.MockTransport(hard_404_handler),
    ) as client_404:
        with pytest.raises(ForsetiApiError, match="HTTP 404"):
            client_404.analyze_ticker("ZZZZ")
    assert not_found_attempts == 1
