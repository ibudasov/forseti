"""Tests for ADK tool adapters: delegation, schema validation, error mapping."""
from __future__ import annotations

import json
from datetime import date

from agents.tools.data_collector import build_structured_data_collector_tool
from agents.tools.risk_engine import build_risk_manager_tool
from agents.tools.rules_engine import build_rules_engine_tool
from agents.tools.ticker_resolver import resolve_ticker
from app.schemas.ticker import DataFreshness, TickerProfileResponse
from app.services.risk import RiskConfig


class TestResolveTicker:
    def test_valid_ticker_is_normalized(self):
        result = resolve_ticker(" nvda ")
        assert result.is_valid is True
        assert result.ticker == "NVDA"
        assert result.error is None

    def test_invalid_ticker_reports_error_without_raising(self):
        result = resolve_ticker("https://broker.example/NVDA")
        assert result.is_valid is False
        assert result.ticker == ""
        assert result.error is not None


class TestStructuredDataCollectorTool:
    def test_delegates_to_build_ticker_profile(self, monkeypatch):
        captured = {}

        def fake_build_ticker_profile(ticker, engine=None, today=None):
            captured["ticker"] = ticker
            captured["engine"] = engine
            captured["today"] = today
            return TickerProfileResponse(
                ticker=ticker,
                name="Test Corp",
                exchange="NASDAQ",
                sector_tag="tech",
                currency="USD",
                is_active=True,
                price_bars_stored=0,
                data_freshness=DataFreshness(stale_threshold_days=5, is_price_data_stale=False),
                next_earnings_date=date(2024, 2, 1),
                warnings=[],
            )

        monkeypatch.setattr(
            "agents.tools.data_collector.build_ticker_profile", fake_build_ticker_profile
        )
        sentinel_engine = object()
        collect = build_structured_data_collector_tool(engine=sentinel_engine, today=date(2024, 1, 1))

        result = collect("NVDA")

        assert result["found"] is True
        assert result["ticker"] == "NVDA"
        assert result["next_earnings_date"] == "2024-02-01"
        json.dumps(result)
        assert captured == {"ticker": "NVDA", "engine": sentinel_engine, "today": date(2024, 1, 1)}

    def test_unknown_ticker_reports_not_found(self, monkeypatch):
        monkeypatch.setattr(
            "agents.tools.data_collector.build_ticker_profile", lambda *a, **k: None
        )

        result = build_structured_data_collector_tool()("ZZZZ")

        assert result == {"found": False, "ticker": "ZZZZ"}


class TestRulesEngineTool:
    def test_veto_short_circuits_checklist(self, monkeypatch):
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_bars", lambda *a, **k: [])
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_technical_feature", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_fundamental", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_macro_daily", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.get_next_earnings_event", lambda *a, **k: None)

        class _FakeVeto:
            rule_id = "rsi_overbought"
            detail = "rsi too high"

        monkeypatch.setattr("agents.tools.rules_engine.check_vetoes", lambda **k: _FakeVeto())

        evaluate = build_rules_engine_tool()
        result = evaluate("NVDA")

        assert result.veto_rule_id == "rsi_overbought"
        assert result.checklist_score == 0

    def test_no_veto_returns_checklist_score(self, monkeypatch):
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_bars", lambda *a, **k: [])
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_technical_feature", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_fundamental", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.get_latest_macro_daily", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.get_next_earnings_event", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.check_vetoes", lambda **k: None)

        class _FakeResult:
            rule_id = "revenue_growth"
            detail = "0.20 > 0.15"

        monkeypatch.setattr(
            "agents.tools.rules_engine.evaluate_checklist", lambda **k: (2, [_FakeResult()])
        )

        evaluate = build_rules_engine_tool()
        result = evaluate("NVDA")

        assert result.veto_rule_id is None
        assert result.checklist_score == 2
        assert result.checklist_reasons == ["revenue_growth: 0.20 > 0.15"]


class TestRiskManagerTool:
    def test_returns_empty_output_when_geometry_unavailable(self, monkeypatch):
        monkeypatch.setattr("agents.tools.risk_engine.get_latest_bars", lambda *a, **k: [])
        monkeypatch.setattr("agents.tools.risk_engine.calculate_risk_levels", lambda *a, **k: None)

        calculate = build_risk_manager_tool(RiskConfig(capital_eur=10000, risk_per_trade_pct=0.01))
        result = calculate("NVDA")

        assert result.entry_low is None
        assert result.downgrade_reason is None

    def test_maps_downgrade_reason(self, monkeypatch):
        from app.services.risk import RiskDowngrade

        monkeypatch.setattr("agents.tools.risk_engine.get_latest_bars", lambda *a, **k: [])
        monkeypatch.setattr(
            "agents.tools.risk_engine.calculate_risk_levels",
            lambda *a, **k: RiskDowngrade(reason="invalid_risk_geometry", detail="bad geometry"),
        )

        calculate = build_risk_manager_tool(RiskConfig(capital_eur=10000, risk_per_trade_pct=0.01))
        result = calculate("NVDA")

        assert result.downgrade_reason == "invalid_risk_geometry"
        assert result.downgrade_detail == "bad geometry"
        assert result.entry_low is None

    def test_risk_rules_and_retriever_tools_forward_pit_and_live_fx(self, monkeypatch):
        from datetime import datetime, timezone
        from decimal import Decimal
        from agents.tools.retrieval import build_retriever_tool

        captured: dict[str, object] = {}

        def _fake_bars(ticker, n, engine=None, as_of_date=None):
            captured["bars_as_of"] = as_of_date
            return []

        monkeypatch.setattr("agents.tools.risk_engine.get_latest_bars", _fake_bars)
        monkeypatch.setattr(
            "agents.tools.risk_engine.get_latest_eur_usd",
            lambda engine=None, as_of_date=None: Decimal("1.15"),
        )

        def _fake_calc(bars, cfg):
            captured["resolved_eur_usd"] = cfg.eur_usd
            return None

        monkeypatch.setattr("agents.tools.risk_engine.calculate_risk_levels", _fake_calc)
        build_risk_manager_tool(
            RiskConfig(capital_eur=10000, risk_per_trade_pct=0.01, eur_usd=None),
            as_of_date=date(2026, 3, 1),
        )("NVDA")
        assert captured["bars_as_of"] == date(2026, 3, 1)
        assert captured["resolved_eur_usd"] == Decimal("1.15")

        rules_as_of: dict[str, object] = {}
        monkeypatch.setattr(
            "agents.tools.rules_engine.get_latest_bars",
            lambda t, n, engine=None, as_of_date=None: rules_as_of.setdefault("bars", as_of_date) and [] or [],
        )
        monkeypatch.setattr(
            "agents.tools.rules_engine.get_latest_technical_feature",
            lambda t, engine=None, as_of_date=None: rules_as_of.setdefault("tech", as_of_date) and None,
        )
        monkeypatch.setattr(
            "agents.tools.rules_engine.get_latest_fundamental",
            lambda t, engine=None, as_of_date=None: rules_as_of.setdefault("fund", as_of_date) and None,
        )
        monkeypatch.setattr(
            "agents.tools.rules_engine.get_latest_macro_daily",
            lambda engine=None, as_of_date=None: rules_as_of.setdefault("macro", as_of_date) and None,
        )
        monkeypatch.setattr("agents.tools.rules_engine.get_next_earnings_event", lambda *a, **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.check_vetoes", lambda **k: None)
        monkeypatch.setattr("agents.tools.rules_engine.evaluate_checklist", lambda **k: (0, []))
        build_rules_engine_tool(today=date(2026, 3, 1))("NVDA")
        assert rules_as_of == {
            "bars": date(2026, 3, 1),
            "tech": date(2026, 3, 1),
            "fund": date(2026, 3, 1),
            "macro": date(2026, 3, 1),
        }

        cutoff = datetime(2026, 3, 1, 23, 59, 59, tzinfo=timezone.utc)
        monkeypatch.setattr(
            "agents.tools.retrieval.retrieve",
            lambda **kwargs: captured.setdefault("published_before", kwargs["published_before"]) and [] or [],
        )
        build_retriever_tool(object(), published_before=cutoff)("NVDA", "growth?")
        assert captured["published_before"] == cutoff
