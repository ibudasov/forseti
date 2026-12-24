"""Gate 2 adversarial & boundary regression tests for Issue #353."""
from __future__ import annotations

from decimal import Decimal
import json
from typing import Any

import pytest

from scripts.paper_trading import (
    BracketOrderPlan,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    SlotCandidate,
    SubmittedOrder,
    TradeSignal,
    build_order_plan,
    compute_candidate_ranking_score,
    rank_trade_candidates,
    run_screen_and_trade,
)
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.automation import _rank_and_cap_stage1_signals


def _stage1_item(
    ticker: str,
    *,
    sector_tag: str | None = "ai",
    risk_reward: Any = 2.0,
    confidence: Any = 0.80,
    ranking_score: Any = None,
    status: str = "ok",
    decision: str | None = "trade",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "ticker": ticker,
        "status": status,
        "decision": decision,
        "entry_range": [99.0, 100.0],
        "stop_loss": 95.0,
        "take_profit": [110.0, 115.0],
        "position_size_eur": 500.0,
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
    return item


def _stage2_trade(
    ticker: str,
    *,
    decision: str = "trade",
    sector_tag: str = "ai",
    risk_reward: float = 2.0,
    confidence: float = 0.85,
) -> dict[str, Any]:
    if decision != "trade":
        return {
            "ticker": ticker,
            "sector_tag": sector_tag,
            "decision": decision,
            "confidence": confidence,
            "warnings": [],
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
    }


class _StubForseti:
    def __init__(
        self,
        *,
        items: list[dict[str, Any]],
        analyze_by_ticker: dict[str, dict[str, Any]] | None = None,
        universe_items: list[dict[str, Any]] | None = None,
    ) -> None:
        self.payload = {
            "generated_at": "2026-12-09T00:15:00Z",
            "engine_version": "v1.rules.0",
            "items": items,
        }
        self.analyze_by_ticker = analyze_by_ticker or {}
        self.universe_items = universe_items or []
        self.analyze_calls: list[str] = []

    def screen_universe(self, **kwargs: Any) -> dict[str, Any]:
        return self.payload

    def analyze_ticker(self, ticker: str, **kwargs: Any) -> dict[str, Any]:
        self.analyze_calls.append(ticker)
        return self.analyze_by_ticker.get(ticker, _stage2_trade(ticker))

    def list_universe(self) -> dict[str, Any]:
        return {"items": list(self.universe_items)}


class _StubBroker:
    def __init__(
        self,
        *,
        equity: str = "100000.00",
        positions: list[PaperPosition] | None = None,
        orders: list[PaperOrder] | None = None,
    ) -> None:
        eq = Decimal(equity)
        self.account = PaperAccount(
            account_number="PA3CHALLENGER",
            status="ACTIVE",
            currency="USD",
            buying_power=eq,
            cash=eq,
            equity=eq,
            portfolio_value=eq,
            trading_blocked=False,
            account_blocked=False,
        )
        self.positions = list(positions or [])
        self.orders = list(orders or [])
        self.submitted_plans: list[BracketOrderPlan] = []

    def get_account(self) -> PaperAccount:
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


def _pos(symbol: str, *, qty: str = "5") -> PaperPosition:
    q = Decimal(qty)
    p = Decimal("100.00")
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
    order_id: str,
    side: str = "buy",
    order_type: str = "limit",
    qty: str = "5",
    filled_qty: Decimal | None = None,
    limit_price: str | None = "100.00",
    stop_price: str | None = None,
) -> PaperOrder:
    return PaperOrder(
        order_id=order_id,
        client_order_id=f"forseti-{symbol.lower()}-{order_id}",
        symbol=symbol,
        side=side,
        order_type=order_type,
        qty=qty,
        filled_qty=filled_qty,
        status="new",
        time_in_force="gtc",
        limit_price=limit_price,
        stop_price=stop_price,
    )


@pytest.mark.parametrize(
    "mode",
    (
        "risk_reward_x_confidence",
        "confidence_desc",
        "risk_reward_desc",
        "ticker_asc",
        "input_order",
        "cross_sectional_rs",
    ),
)
def test_stage1_ranking_matches_portfolio_risk_rank_trade_candidates(mode: str):
    signals = [
        TradeSignal(
            ticker=ticker,
            decision="trade",
            entry_range=(Decimal("99"), Decimal("100")),
            stop_loss=Decimal("95"),
            take_profit=(Decimal("110"), Decimal("115")),
            risk_reward=rr,
            confidence=conf,
            ranking_score=rs,
            position_size_eur=Decimal("500"),
        )
        for ticker, rr, conf, rs in [
            ("AAA", Decimal("2.0"), Decimal("0.8"), Decimal("0.5")),
            ("BBB", Decimal("2.0"), Decimal("0.8"), Decimal("0.9")),
            ("CCC", Decimal("3.0"), Decimal("0.5"), None),
            ("DDD", None, Decimal("0.9"), None),
            ("EEE", Decimal("-1.0"), Decimal("0.9"), None),
        ]
    ]
    stage1_selected, stage1_skips = _rank_and_cap_stage1_signals(
        signals,
        slot_ranking=mode,  # type: ignore[arg-type]
        max_analyze_candidates=None,
    )
    assert stage1_skips == []

    candidates: list[SlotCandidate] = []
    for idx, sig in enumerate(signals, start=1):
        plan = build_order_plan(sig)
        assert isinstance(plan, BracketOrderPlan)
        score = compute_candidate_ranking_score(sig, plan, mode)  # type: ignore[arg-type]
        candidates.append(SlotCandidate(index=idx, signal=sig, plan=plan, sector_tag="ai", ranking_score=score))

    stage2_ranked = rank_trade_candidates(candidates, mode)  # type: ignore[arg-type]
    assert [sig.ticker for sig in stage1_selected] == [cand.signal.ticker for cand in stage2_ranked]


@pytest.mark.parametrize(
    "mode",
    (
        "risk_reward_x_confidence",
        "confidence_desc",
        "risk_reward_desc",
        "ticker_asc",
        "input_order",
        "cross_sectional_rs",
    ),
)
def test_stage1_ranking_handles_non_finite_negative_and_zero_risk_without_crashing(mode: str):
    signals = [
        TradeSignal(ticker="NAN_RR", decision="trade", risk_reward=Decimal("NaN"), confidence=Decimal("0.8")),
        TradeSignal(ticker="INF_CONF", decision="trade", risk_reward=Decimal("2.0"), confidence=Decimal("Infinity")),
        TradeSignal(
            ticker="NINF_RS",
            decision="trade",
            risk_reward=Decimal("2.0"),
            confidence=Decimal("0.8"),
            ranking_score=Decimal("-Infinity"),
        ),
        TradeSignal(ticker="NEG_RR", decision="trade", risk_reward=Decimal("-2.5"), confidence=Decimal("0.8")),
        TradeSignal(
            ticker="ZERO_RISK",
            decision="trade",
            entry_range=(Decimal("100"), Decimal("100")),
            stop_loss=Decimal("100"),
            take_profit=(Decimal("110"), Decimal("115")),
            confidence=Decimal("0.8"),
        ),
        TradeSignal(ticker="GOOD", decision="trade", risk_reward=Decimal("3.0"), confidence=Decimal("0.9")),
    ]
    selected, skipped = _rank_and_cap_stage1_signals(
        signals,
        slot_ranking=mode,  # type: ignore[arg-type]
        max_analyze_candidates=3,
    )
    assert len(selected) == 3
    assert len(skipped) == 3
    assert all(item.reason == "analyze_cap_reached" for item in skipped)


def test_five_of_six_slots_filled_allows_10_stage2_candidates_and_fills_last_slot_only(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("PAPER_MAX_ANALYZE_CANDIDATES", raising=False)
    positions = [_pos(f"P{i}") for i in range(1, 6)]
    broker = _StubBroker(equity="100000.00", positions=positions)
    items = [
        _stage1_item(f"C{i:02d}", sector_tag=f"sec{i}", risk_reward=3.0 - (i * 0.1))
        for i in range(1, 11)
    ]
    analyze_map: dict[str, dict[str, Any]] = {
        "C01": _stage2_trade("C01", decision="watchlist", sector_tag="sec1"),
        "C02": _stage2_trade("C02", decision="no_trade", sector_tag="sec2"),
    }
    for i in range(3, 11):
        analyze_map[f"C{i:02d}"] = _stage2_trade(
            f"C{i:02d}",
            decision="trade",
            sector_tag=f"sec{i}",
            risk_reward=3.0 - (i * 0.1),
        )
    forseti = _StubForseti(items=items, analyze_by_ticker=analyze_map)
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
        risk_config=cfg,
        sector_by_ticker={f"P{i}": f"psec{i}" for i in range(1, 6)},
    )

    assert len(forseti.analyze_calls) == 10
    assert report.stage2_analyzed_count == 10
    assert report.stage2_skipped_pre_analyze_count == 0
    assert [plan.symbol for plan in broker.submitted_plans] == ["C03"]
    assert report.portfolio_risk_after is not None
    assert report.portfolio_risk_after.active_slots_count == 6


def test_mixed_error_decision_batch_and_allow_duplicate_in_same_stage1_batch():
    forseti = _StubForseti(
        items=[
            {"ticker": "ERR1", "status": "error", "decision": None, "error": "fail"},
            {"ticker": "ERR2", "status": "error", "decision": "trade", "error": "corrupt"},
            {"ticker": "WATCH1", "status": "ok", "decision": "watchlist", "checklist_score": 9},
            _stage1_item("nvda", sector_tag="ai", risk_reward=2.5),
            _stage1_item("NVDA", sector_tag="ai", risk_reward=3.0),
        ]
    )
    broker = _StubBroker(equity="100000.00")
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
        allow_duplicate=True,
        risk_config=cfg,
    )

    assert forseti.analyze_calls == ["NVDA", "NVDA"]
    assert report.pre_analyze_skips == ()
    assert [plan.symbol for plan in broker.submitted_plans] == ["NVDA", "NVDA"]
    assert len({plan.client_order_id for plan in broker.submitted_plans}) == 2


def test_zero_qty_position_and_sell_or_filled_orders_do_not_consume_portfolio_slots():
    broker = _StubBroker(
        positions=[
            _pos("ZERO", qty="0"),
            _pos("P1", qty="5"),
        ],
        orders=[
            _order("P1", order_id="sl1", side="sell", order_type="stop", limit_price=None, stop_price="95.00"),
            _order("SELLONLY", order_id="s1", side="sell", order_type="limit", limit_price="110.00"),
            _order("BUY1", order_id="b1", side="buy"),
            _order("BUYFILLED", order_id="bf1", side="buy", qty="5", filled_qty=Decimal("5")),
        ],
    )
    forseti = _StubForseti(
        items=[
            _stage1_item("ZERO", sector_tag="ai"),
            _stage1_item("SELLONLY", sector_tag="ai"),
            _stage1_item("BUY1", sector_tag="ai"),
            _stage1_item("NEW1", sector_tag="defence"),
        ]
    )
    cfg = PortfolioRiskConfig(max_open_positions=3, max_positions_per_sector=1)

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=False,
        risk_config=cfg,
        sector_by_ticker={"P1": "ai", "BUY1": "space"},
    )

    assert report.portfolio_risk_before is not None
    assert report.portfolio_risk_before.active_slots_count == 2
    assert [(s.ticker, s.reason) for s in report.pre_analyze_skips] == [
        ("ZERO", "sector_cap_pre_analyze"),
        ("SELLONLY", "duplicate_symbol_pre_analyze"),
        ("BUY1", "duplicate_symbol_pre_analyze"),
    ]
    assert forseti.analyze_calls == ["NEW1"]


def test_universe_sector_fallback_skips_stage1_candidate_missing_sector_tag():
    broker = _StubBroker(positions=[_pos("POS1"), _pos("POS2")])
    forseti = _StubForseti(
        items=[_stage1_item("CCJ", sector_tag=None)],
        universe_items=[{"ticker": "CCJ", "sector_tag": "nuclear"}],
    )
    cfg = PortfolioRiskConfig(max_open_positions=6, max_positions_per_sector=2)

    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=False,
        risk_config=cfg,
        sector_by_ticker={"POS1": "nuclear", "POS2": "nuclear"},
    )

    assert forseti.analyze_calls == []
    assert [(s.ticker, s.reason) for s in report.pre_analyze_skips] == [("CCJ", "sector_cap_pre_analyze")]


def test_cli_and_env_edge_inputs_for_max_analyze_candidates(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PAPER_MAX_ANALYZE_CANDIDATES", raising=False)

    assert PortfolioRiskConfig.from_env({}).max_analyze_candidates == 12
    assert PortfolioRiskConfig.from_env({"PAPER_MAX_ANALYZE_CANDIDATES": ""}).max_analyze_candidates is None

    parser = cli_main.build_parser()
    for raw, expected in ((" 12 ", 12), ("NONE", None), ("", None)):
        args = parser.parse_args(["--screen-and-analyze", "--max-analyze-candidates", raw])
        assert cli_main._resolve_risk_config(args).max_analyze_candidates == expected

    uncapped_args = parser.parse_args(
        ["--screen-and-analyze", "--no-portfolio-caps", "--max-analyze-candidates", "5"]
    )
    assert cli_main._resolve_risk_config(uncapped_args).max_analyze_candidates is None

    for bad_raw in ("0", "-5", "true"):
        args = parser.parse_args(["--screen-and-analyze", "--max-analyze-candidates", bad_raw])
        with pytest.raises(ValueError):
            cli_main._resolve_risk_config(args)


def test_redaction_strips_account_number_and_scrubs_sensitive_details():
    broker = _StubBroker(positions=[_pos("DUP1")])
    forseti = _StubForseti(items=[_stage1_item("DUP1"), _stage1_item("KEEP1")])
    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=False,
        risk_config=PortfolioRiskConfig(max_open_positions=6, max_positions_per_sector=2),
        sector_by_ticker={"DUP1": "ai"},
    )
    serialized = json.dumps(report.to_dict())
    assert "PA3CHALLENGER" not in serialized
