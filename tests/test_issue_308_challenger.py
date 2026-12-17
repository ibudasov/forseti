from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from typing import Any

import httpx
import pytest

from agents.orchestration.blackboard import apply_technical_effect_to_response
from app.db.models import PriceBar, Security
from app.schemas.analyze import AnalyzeResponse
from app.schemas.backtest import BacktestStrategyConfig
from app.schemas.technicals import TechnicalAgentEffect, TechnicalAgentVersionStamp
from app.services import analyzer as analyzer_module
from app.services import screening as screening_module
from app.services.backtest.simulator import _compute_trade_levels
from app.services.risk import RiskConfig, RiskDowngrade, TradeLevels, calculate_risk_levels
from app.settings import Settings
from app.trust.invariants import check_risk_field_equality
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.alpaca_client import AlpacaApiError, AlpacaCredentials, AlpacaPaperClient
from scripts.paper_trading.attribution import build_realized_attribution
from scripts.paper_trading.automation import render_auto_markdown, run_screen_and_trade
from scripts.paper_trading.lifecycle import reconcile_lifecycle
from scripts.paper_trading.models import (
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SubmittedOrder,
    TradeSignal,
)
from scripts.paper_trading.planner import build_order_plan, build_order_plans
from scripts.paper_trading.runner import execute_signals


def _make_bars(
    *,
    close_price: Decimal,
    low_20: Decimal,
    high_60: Decimal,
    count: int = 60,
) -> list[PriceBar]:
    d0 = date(2026, 1, 2)
    bars: list[PriceBar] = []
    for idx in range(count):
        high_val = high_60 if idx == 10 else close_price
        low_val = low_20 if idx == count - 15 else close_price
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=d0 + timedelta(days=idx),
                open=close_price,
                high=high_val,
                low=low_val,
                close=close_price,
                volume=1_500_000,
            )
        )
    return bars


class _NestedOcoBreakevenBroker:
    def __init__(self) -> None:
        self.replaced: list[tuple[str, Decimal]] = []

    def list_open_positions(self) -> list[PaperPosition]:
        return [
            PaperPosition(
                symbol="NVDA",
                qty=Decimal("5"),
                side="long",
                avg_entry_price=Decimal("100.00"),
                current_price=Decimal("115.00"),
                market_value=Decimal("575.00"),
                unrealized_pl=Decimal("75.00"),
            )
        ]

    def list_open_orders(self) -> list[PaperOrder]:
        return [
            PaperOrder(
                order_id="tp2-limit-1",
                client_order_id="uuid-tp2-limit",
                symbol="NVDA",
                side="sell",
                order_type="limit",
                qty="5",
                status="new",
                time_in_force="gtc",
                limit_price="120.00",
                legs=(
                    PaperOrder(
                        order_id="tp2-sl-1",
                        client_order_id="uuid-tp2-sl",
                        symbol="NVDA",
                        side="sell",
                        order_type="stop",
                        qty="5",
                        status="held",
                        time_in_force="gtc",
                        stop_price="92.00",
                    ),
                ),
            )
        ]

    def list_closed_orders(
        self,
        *,
        after: datetime | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[PaperOrder], bool]:
        del after, limit, max_pages
        return [
            PaperOrder(
                order_id="parent-tp1",
                client_order_id="forseti-nvda-trace1-tp1",
                symbol="NVDA",
                side="buy",
                order_type="limit",
                qty="5",
                status="filled",
                time_in_force="gtc",
                filled_qty=Decimal("5"),
                filled_avg_price=Decimal("100.00"),
                filled_at=datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc),
                legs=(
                    PaperOrder(
                        order_id="tp1-limit-1",
                        client_order_id="uuid-tp1-limit",
                        symbol="NVDA",
                        side="sell",
                        order_type="limit",
                        qty="5",
                        status="filled",
                        time_in_force="gtc",
                        filled_qty=Decimal("5"),
                        filled_avg_price=Decimal("115.00"),
                        filled_at=datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc),
                    ),
                ),
            ),
            PaperOrder(
                order_id="parent-tp2",
                client_order_id="forseti-nvda-trace1-tp2",
                symbol="NVDA",
                side="buy",
                order_type="limit",
                qty="5",
                status="filled",
                time_in_force="gtc",
                filled_qty=Decimal("5"),
                filled_avg_price=Decimal("100.00"),
                filled_at=datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc),
                legs=(
                    PaperOrder(
                        order_id="tp2-limit-1",
                        client_order_id="uuid-tp2-limit",
                        symbol="NVDA",
                        side="sell",
                        order_type="limit",
                        qty="5",
                        status="new",
                        time_in_force="gtc",
                    ),
                    PaperOrder(
                        order_id="tp2-sl-1",
                        client_order_id="uuid-tp2-sl",
                        symbol="NVDA",
                        side="sell",
                        order_type="stop",
                        qty="5",
                        status="held",
                        time_in_force="gtc",
                        stop_price="92.00",
                    ),
                ),
            ),
        ], False

    def cancel_order(self, order_id: str) -> None:
        del order_id

    def replace_order_stop(self, order_id: str, *, stop_price: Decimal) -> PaperOrder:
        self.replaced.append((order_id, stop_price))
        return PaperOrder(
            order_id=order_id,
            client_order_id="uuid-tp2-sl",
            symbol="NVDA",
            side="sell",
            order_type="stop",
            qty="5",
            status="held",
            time_in_force="gtc",
            stop_price=str(stop_price),
        )

    def close_position(self, symbol: str, *, qty: Decimal | None = None) -> SubmittedOrder:
        del qty
        return SubmittedOrder(
            order_id="close-unused",
            client_order_id="",
            symbol=symbol,
            status="accepted",
            qty="5",
        )


class _ReentrySnapshotBroker:
    def __init__(self) -> None:
        self.closed: list[str] = []

    def list_open_positions(self) -> list[PaperPosition]:
        return [
            PaperPosition(
                symbol="NVDA",
                qty=Decimal("5"),
                side="long",
                avg_entry_price=Decimal("100.00"),
                current_price=Decimal("101.00"),
                market_value=Decimal("505.00"),
                unrealized_pl=Decimal("5.00"),
            )
        ]

    def list_open_orders(self) -> list[PaperOrder]:
        return []

    def list_closed_orders(
        self,
        *,
        after: datetime | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[PaperOrder], bool]:
        del after, limit, max_pages
        return [
            PaperOrder(
                order_id="new-buy",
                client_order_id="forseti-nvda-new",
                symbol="NVDA",
                side="buy",
                order_type="limit",
                qty="5",
                status="filled",
                time_in_force="gtc",
                filled_qty=Decimal("5"),
                filled_avg_price=Decimal("100.00"),
                filled_at=datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc),
            ),
            PaperOrder(
                order_id="old-buy",
                client_order_id="forseti-nvda-old",
                symbol="NVDA",
                side="buy",
                order_type="limit",
                qty="5",
                status="filled",
                time_in_force="gtc",
                filled_qty=Decimal("5"),
                filled_avg_price=Decimal("80.00"),
                filled_at=datetime(2026, 9, 1, 15, 0, tzinfo=timezone.utc),
            ),
        ], False

    def cancel_order(self, order_id: str) -> None:
        del order_id

    def replace_order_stop(self, order_id: str, *, stop_price: Decimal) -> PaperOrder:
        raise AssertionError(f"Unexpected stop replace for {order_id} @ {stop_price}")

    def close_position(self, symbol: str, *, qty: Decimal | None = None) -> SubmittedOrder:
        del qty
        self.closed.append(symbol)
        return SubmittedOrder(
            order_id="close-1",
            client_order_id="",
            symbol=symbol,
            status="accepted",
            qty="5",
        )


def test_risk_fx_caps_zero_boundary_and_bracket_geometry_parity() -> None:
    bars = _make_bars(close_price=Decimal("100.00"), low_20=Decimal("97.00"), high_60=Decimal("140.00"))
    for eur_usd in (Decimal("0.85"), Decimal("1.10"), Decimal("1.25")):
        usd_levels = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("200000"),
                risk_per_trade_pct=Decimal("0.01"),
                max_position_size_eur=Decimal("10000"),
                max_risk_per_trade_eur=Decimal("1000"),
                currency="USD",
                eur_usd=eur_usd,
                tp1_policy="r_multiple",
            ),
        )
        assert isinstance(usd_levels, TradeLevels)
        assert usd_levels.stop_loss <= usd_levels.entry_high - Decimal("0.01")
        assert usd_levels.take_profit_1 >= usd_levels.entry_high + Decimal("0.01")
        assert usd_levels.position_size_usd == Decimal(usd_levels.shares) * usd_levels.entry_high
        assert usd_levels.position_size_eur <= Decimal("10000.00")

        plan = build_order_plan(
            TradeSignal(
                ticker="TEST",
                decision="trade",
                entry_range=(usd_levels.entry_low, usd_levels.entry_high),
                stop_loss=usd_levels.stop_loss,
                take_profit=(usd_levels.take_profit_1, usd_levels.take_profit_2),
                risk_reward=usd_levels.risk_reward,
                position_size_eur=usd_levels.position_size_eur,
                shares=usd_levels.shares,
                position_size_usd=usd_levels.position_size_usd,
                fx_usd_per_eur=usd_levels.fx_usd_per_eur,
            )
        )
        assert not hasattr(plan, "reason")

    eur_levels = calculate_risk_levels(
        bars,
        RiskConfig(
            capital_eur=Decimal("200000"),
            risk_per_trade_pct=Decimal("0.02"),
            max_risk_per_trade_eur=Decimal("1000"),
            currency="EUR",
            eur_usd=None,
            tp1_policy="r_multiple",
        ),
    )
    assert isinstance(eur_levels, TradeLevels)
    assert eur_levels.fx_usd_per_eur == Decimal("1.0")
    assert eur_levels.position_size_usd is None
    assert eur_levels.shares == 200

    zero_cap = calculate_risk_levels(
        bars,
        RiskConfig(
            capital_eur=Decimal("10000"),
            risk_per_trade_pct=Decimal("0.01"),
            max_position_size_eur=Decimal("50"),
            eur_usd=Decimal("1.10"),
        ),
    )
    assert isinstance(zero_cap, RiskDowngrade)
    assert zero_cap.reason == "position_size_zero"


def test_settings_screening_overrides_and_trust_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="TP1_R_MULTIPLE"):
        Settings(_env_file=None, TP1_POLICY="r_multiple", TP1_R_MULTIPLE=1.4, RISK_REWARD_MIN=1.5)

    captured_calls: list[dict[str, Any]] = []

    def fake_analyze(symbol: str, engine: Any = None, today: Any = None, **kwargs: Any) -> AnalyzeResponse:
        del engine, today
        captured_calls.append({"symbol": symbol, **kwargs})
        return AnalyzeResponse(
            ticker=symbol,
            decision="trade",
            entry_range=(100.0, 102.0),
            stop_loss=92.0,
            take_profit=(118.0, 122.0),
            risk_reward=1.6,
            position_size_eur=5000.0,
            shares=54,
            position_size_usd=5508.0,
            fx_usd_per_eur=1.10,
            confidence=0.85,
            reasons=[],
            warnings=[],
            engine_version="v1.rules.0",
            trace_id="t1",
        )

    sec = Security(id=1, ticker="NVDA", name="NVIDIA", exchange="NASDAQ", sector_tag="ai", currency="USD")
    monkeypatch.setattr(screening_module, "list_active_securities", lambda engine=None: [sec])
    monkeypatch.setattr(screening_module, "get_latest_eur_usd", lambda engine=None, as_of_date=None: Decimal("1.10"))
    monkeypatch.setattr(analyzer_module, "analyze", fake_analyze)

    resp = screening_module.run_screening(
        account_size_eur=50000.0,
        risk_percentage=0.02,
        max_position_size_eur=12500.0,
    )
    assert resp.fx_usd_per_eur == 1.10
    assert captured_calls == [
        {
            "symbol": "NVDA",
            "account_size_eur": 50000.0,
            "risk_percentage": 0.02,
            "max_position_size_eur": 12500.0,
        }
    ]

    det = fake_analyze("NVDA")
    mutated = det.model_copy(update={"shares": 55})
    violations = check_risk_field_equality(det, mutated)
    assert [v.details["field_name"] for v in violations] == ["shares"]

    effect = TechnicalAgentEffect(
        mode="enforced",
        accepted=True,
        assessment_status="completed",
        overall_signal="negative",
        trend_state="downtrend",
        momentum_state="weakening",
        raw_adjustment=-2,
        applied_adjustment=-2,
        baseline_technical_score=4,
        adjusted_technical_score=2,
        baseline_total_score=8,
        adjusted_total_score=6,
        baseline_decision="trade",
        counterfactual_decision="watchlist",
        final_decision="watchlist",
        decision_changed=True,
        baseline_confidence=0.85,
        final_confidence=0.70,
        versions=TechnicalAgentVersionStamp(
            context_schema_version="1.0",
            assessment_schema_version="1.0",
            prompt_version="ta.v1",
            model_name="gemini",
            policy_version="ta_policy.v1",
        ),
    )
    downgraded = det.model_copy(deep=True)
    apply_technical_effect_to_response(effect, downgraded)
    assert downgraded.shares is None
    assert downgraded.position_size_usd is None
    assert downgraded.fx_usd_per_eur is None


def test_split_bracket_combined_buying_power_and_malformed_alpaca_orders() -> None:
    sig = TradeSignal(
        ticker="NVDA",
        decision="trade",
        entry_range=(Decimal("100.00"), Decimal("102.00")),
        stop_loss=Decimal("92.00"),
        take_profit=(Decimal("118.00"), Decimal("122.00")),
        risk_reward=Decimal("1.60"),
        position_size_eur=Decimal("1020.00"),
        shares=10,
        position_size_usd=Decimal("1020.00"),
        fx_usd_per_eur=Decimal("1.00"),
        trace_id="t" * 125,
    )
    plans = build_order_plans(sig, split_tp2=True, tp1_partial_exit_pct=Decimal("0.5"))
    assert isinstance(plans, list) and len(plans) == 2
    assert len(plans[0].client_order_id) <= 128 and plans[0].client_order_id.endswith("-tp1")
    assert len(plans[1].client_order_id) <= 128 and plans[1].client_order_id.endswith("-tp2")
    assert plans[0].qty + plans[1].qty == 10

    class _TightBpBroker:
        def __init__(self) -> None:
            self.submitted: list[str] = []

        def get_account(self) -> PaperAccount:
            return PaperAccount(
                account_number="PA3SECRETBP",
                status="ACTIVE",
                currency="USD",
                buying_power=Decimal("800.00"),
                cash=Decimal("800.00"),
                equity=Decimal("800.00"),
                portfolio_value=Decimal("800.00"),
                trading_blocked=False,
                account_blocked=False,
            )

        def list_open_positions(self) -> list[PaperPosition]:
            return []

        def list_open_orders(self) -> list[PaperOrder]:
            return []

        def submit_bracket_order(self, plan: Any) -> SubmittedOrder:
            self.submitted.append(plan.client_order_id)
            raise AssertionError("Combined buying power check should reject before submitting -tp1")

    broker = _TightBpBroker()
    report = execute_signals([sig], broker=broker, execute=True, split_tp2=True)
    assert report.results[0].reason == "insufficient_buying_power"
    assert broker.submitted == []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/orders":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "bad-1",
                        "client_order_id": "forseti-nvda-bad",
                        "symbol": "nvda",
                        "side": "buy",
                        "type": "limit",
                        "qty": "5",
                        "status": "filled",
                        "time_in_force": "gtc",
                        "filled_qty": "NaN",
                        "filled_avg_price": "true",
                        "created_at": "invalid",
                        "filled_at": None,
                        "legs": [None, {"symbol": ""}],
                    }
                ],
            )
        if request.url.path == "/v2/account/activities/FILL":
            return httpx.Response(
                200,
                json=[
                    {"id": "f-bad", "symbol": "NVDA", "side": "sell", "qty": "Infinity", "price": "10", "order_id": "x"},
                    {"id": "f-bool", "symbol": "NVDA", "side": "sell", "qty": True, "price": "10", "order_id": "x"},
                ],
            )
        return httpx.Response(200, json=[])

    client = AlpacaPaperClient(AlpacaCredentials("PKTESTKEY1234567890", "sec"), transport=httpx.MockTransport(handler))
    closed, trunc = client.list_closed_orders(limit=1, max_pages=1)
    fills, f_trunc = client.list_fill_activities(page_size=2, max_pages=1)
    assert trunc is True and f_trunc is True
    assert closed[0].filled_qty is None and closed[0].filled_avg_price is None and closed[0].legs == ()
    assert fills == []


def test_time_stop_close_failed_unprotected() -> None:
    class _FailingCloseBroker:
        def __init__(self) -> None:
            self.canceled: list[str] = []
            self.close_calls = 0

        def list_open_positions(self) -> list[PaperPosition]:
            return [
                PaperPosition(
                    symbol="NVDA",
                    qty=Decimal("5"),
                    side="long",
                    avg_entry_price=Decimal("100.00"),
                    current_price=Decimal("99.00"),
                    market_value=Decimal("495.00"),
                    unrealized_pl=Decimal("-5.00"),
                )
            ]

        def list_open_orders(self) -> list[PaperOrder]:
            return [
                PaperOrder(
                    order_id="sl-1",
                    client_order_id="uuid-sl",
                    symbol="NVDA",
                    side="sell",
                    order_type="stop",
                    qty="5",
                    status="new",
                    time_in_force="gtc",
                    stop_price="92.00",
                )
            ]

        def list_closed_orders(
            self,
            *,
            after: datetime | None = None,
            limit: int = 100,
            max_pages: int = 10,
        ) -> tuple[list[PaperOrder], bool]:
            del after, limit, max_pages
            return [], False

        def cancel_order(self, order_id: str) -> None:
            self.canceled.append(order_id)

        def replace_order_stop(self, order_id: str, *, stop_price: Decimal) -> PaperOrder:
            raise AssertionError(f"Unexpected replace for {order_id} @ {stop_price}")

        def close_position(self, symbol: str, *, qty: Decimal | None = None) -> SubmittedOrder:
            del symbol, qty
            self.close_calls += 1
            raise AlpacaApiError("settlement race at https://secret.a.run.app", status_code=422)

    broker = _FailingCloseBroker()
    snaps = [{"client_order_id": "forseti-nvda-1", "ticker": "NVDA", "order_plan": {"time_stop_at": "2026-12-01"}}]
    report = reconcile_lifecycle(
        broker=broker,
        snapshots=snaps,
        execute=True,
        now_utc=datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc),
    )
    assert broker.canceled == ["sl-1"]
    assert broker.close_calls == 2
    assert report.has_failures is True
    assert report.actions[0].action == "time_stop_close_failed_unprotected"
    assert "secret.a.run.app" not in report.actions[0].detail


def test_status_json_and_auto_markdown_redaction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:

    class _FakeForseti:
        def screen_universe(self, **_kwargs: Any) -> dict[str, Any]:
            return {"items": []}

        def analyze_ticker(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {}

    auto = run_screen_and_trade(forseti=_FakeForseti(), broker=None, execute=False)
    md = render_auto_markdown(auto)
    assert "Forseti Automated Paper Trading Summary" in md

    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK1234567890ABCDEF")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET999")

    def status_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(
                200,
                json={
                    "account_number": "PA3CHALLENGER99",
                    "status": "ACTIVE",
                    "currency": "USD",
                    "buying_power": "10000.00",
                    "cash": "10000.00",
                    "equity": "10000.00",
                    "portfolio_value": "10000.00",
                },
            )
        return httpx.Response(200, json=[])

    orig_alpaca = cli_main.AlpacaPaperClient
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kw: orig_alpaca(creds, transport=httpx.MockTransport(status_handler), **kw),
    )
    assert cli_main.main(["--status", "--json"]) == 0
    raw = capsys.readouterr().out
    assert "PA3CHALLENGER99" not in raw
    assert "account_number" not in json.loads(raw)["account"]


def test_fx_reciprocal_parity_between_risk_and_simulator() -> None:
    bars = _make_bars(close_price=Decimal("125.00"), low_20=Decimal("120.00"), high_60=Decimal("200.00"))
    eur_usd = Decimal("0.85")
    risk_res = calculate_risk_levels(
        bars,
        RiskConfig(
            capital_eur=Decimal("15000.00"),
            risk_per_trade_pct=Decimal("0.01"),
            eur_usd=eur_usd,
            tp1_policy="r_multiple",
            tp1_r_multiple=Decimal("1.5"),
        ),
    )
    assert isinstance(risk_res, TradeLevels)
    bt_res = _compute_trade_levels(
        bars,
        Decimal("15000.00"),
        BacktestStrategyConfig(
            account_size_eur=Decimal("15000.00"),
            risk_percentage=Decimal("0.01"),
            fx_eur_per_usd=Decimal("1") / eur_usd,
            tp1_policy="r_multiple",
            tp1_r_multiple=Decimal("1.5"),
        ),
    )
    assert bt_res is not None
    assert bt_res[5] == risk_res.shares


def test_lifecycle_breakeven_stop_finds_nested_oco_stop_leg() -> None:
    broker = _NestedOcoBreakevenBroker()
    report = reconcile_lifecycle(
        broker=broker,
        execute=True,
        trailing_stop_policy="breakeven_after_tp1",
        now_utc=datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc),
    )
    assert broker.replaced == [("tp2-sl-1", Decimal("100.00"))]
    assert any(a.action == "moved_stop_breakeven" for a in report.actions)


def test_attribution_does_not_steal_unlinked_exit_for_still_open_position() -> None:
    e1_open = PaperOrder(
        order_id="e1",
        client_order_id="forseti-nvda-1",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="10",
        status="filled",
        time_in_force="gtc",
        limit_price="100.00",
        filled_qty=Decimal("10"),
        filled_avg_price=Decimal("100.00"),
        filled_at=datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc),
        legs=(
            PaperOrder(
                order_id="e1-tp",
                client_order_id="uuid-1",
                symbol="NVDA",
                side="sell",
                order_type="limit",
                qty="10",
                status="new",
                time_in_force="gtc",
                limit_price="120.00",
            ),
        ),
    )
    e2_closed = PaperOrder(
        order_id="e2",
        client_order_id="forseti-nvda-2",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="10",
        status="filled",
        time_in_force="gtc",
        limit_price="105.00",
        filled_qty=Decimal("10"),
        filled_avg_price=Decimal("105.00"),
        filled_at=datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc),
        legs=(
            PaperOrder(
                order_id="e2-tp",
                client_order_id="uuid-3",
                symbol="NVDA",
                side="sell",
                order_type="limit",
                qty="10",
                status="canceled",
                time_in_force="gtc",
                limit_price="125.00",
            ),
        ),
    )
    x2_manual = PaperOrder(
        order_id="x2",
        client_order_id="manual-close-2",
        symbol="NVDA",
        side="sell",
        order_type="market",
        qty="10",
        status="filled",
        time_in_force="day",
        filled_qty=Decimal("10"),
        filled_avg_price=Decimal("115.00"),
        filled_at=datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc),
    )
    open_pos = [
        PaperPosition(
            symbol="NVDA",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("110.00"),
            market_value=Decimal("1100.00"),
            unrealized_pl=Decimal("100.00"),
        )
    ]
    open_orders = [e1_open.legs[0]]

    attr = build_realized_attribution(
        closed_orders=[e1_open, e2_closed, x2_manual],
        fill_activities=[],
        open_positions=open_pos,
        open_orders=open_orders,
        snapshots=[],
        trading_date_et=date(2026, 12, 4),
    )
    assert len(attr.trades) == 1
    assert attr.trades[0].client_order_id == "forseti-nvda-2"
    assert attr.trades[0].realized_pnl_usd == Decimal("100.00")


def test_lifecycle_reentered_position_without_snapshot_ignores_older_closed_snapshot() -> None:
    broker = _ReentrySnapshotBroker()
    old_snapshots = [
        {
            "client_order_id": "forseti-nvda-old",
            "ticker": "NVDA",
            "order_plan": {"time_stop_at": "2026-10-28"},
        }
    ]
    report = reconcile_lifecycle(
        broker=broker,
        snapshots=old_snapshots,
        execute=True,
        now_utc=datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc),
    )
    assert broker.closed == []
    assert report.actions == ()
