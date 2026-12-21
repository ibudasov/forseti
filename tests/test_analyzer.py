"""Tests for analyzer module."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.db.models import EarningsEvent, Fundamental, PriceBar, TechnicalFeature
from app.schemas.analyze import AnalyzeRequest
from app.services.analyzer import analyze, analyze_request, validate_and_normalize_ticker
from app.settings import get_settings


def test_validate_and_normalize_ticker_uppercases_and_trims():
    assert validate_and_normalize_ticker(" nvda ") == "NVDA"


def test_validate_and_normalize_ticker_rejects_url_like_input():
    with pytest.raises(ValueError):
        validate_and_normalize_ticker("https://broker.example/NVDA")


def test_validate_and_normalize_ticker_rejects_empty():
    with pytest.raises(ValueError):
        validate_and_normalize_ticker("   ")


def test_validate_and_normalize_ticker_rejects_too_long():
    with pytest.raises(ValueError):
        validate_and_normalize_ticker("TOOLONGTICKER")


def test_validate_and_normalize_ticker_rejects_invalid_chars():
    with pytest.raises(ValueError):
        validate_and_normalize_ticker("NV$DA")


def _active_security(is_active: bool = True):
    return SimpleNamespace(id=1, is_active=is_active)


def _build_bars(
    count: int,
    latest_close: Decimal = Decimal("100"),
    latest_bar_date: date = date(2026, 1, 1),
):
    bars = []
    start_date = latest_bar_date - timedelta(days=count - 1)
    for index in range(count):
        close = latest_close if index == count - 1 else Decimal("100")
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=start_date + timedelta(days=index),
                open=close,
                high=close + Decimal("1"),
                low=close - Decimal("1"),
                close=close,
                volume=1_000_000,
            )
        )
    return bars


def _patch_analyzer_dependencies(
    monkeypatch,
    *,
    security,
    bars,
    technical_feature=None,
    fundamental=None,
    vix=None,
    eur_usd: Decimal | None = Decimal("1.10"),
    earnings_event=None,
):
    monkeypatch.setattr("app.services.analyzer.get_security", lambda symbol, engine=None: security)
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_bars",
        lambda symbol, limit, engine=None, as_of_date=None: list(reversed(bars)),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_technical_feature",
        lambda symbol, engine=None, as_of_date=None: technical_feature,
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_fundamental",
        lambda symbol, engine=None, as_of_date=None: fundamental,
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_macro_daily",
        lambda engine=None, as_of_date=None: SimpleNamespace(vix=vix) if vix is not None else None,
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_eur_usd",
        lambda engine=None, as_of_date=None: eur_usd,
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_next_earnings_event",
        lambda symbol, on_or_after, engine=None: (
            earnings_event
            if earnings_event is not None and earnings_event.report_date >= on_or_after
            else None
        ),
    )


def test_analyze_unknown_security_returns_unknown_security_diagnosis(monkeypatch):
    monkeypatch.setattr("app.services.analyzer.get_security", lambda symbol, engine=None: None)

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.decision == "no_trade"
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "unknown_security"
    assert response.diagnosis.debug_reason == "unknown_security/ticker_not_found: security not found: NVDA"


def test_analyze_without_price_bars_returns_data_gate_no_price_data(monkeypatch):
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=[],
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.decision == "no_trade"
    assert response.warnings == ["no_price_data"]
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "data_gate"
    assert response.diagnosis.rule_id == "no_price_data"
    assert response.diagnosis.debug_reason == "data_gate/no_price_data: no price data available"


def test_analyze_with_one_bar_keeps_watchlist_behavior_and_reason(monkeypatch):
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=_build_bars(1),
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.decision == "watchlist"
    assert response.warnings == ["insufficient_price_data"]
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "data_gate"
    assert response.diagnosis.rule_id == "insufficient_price_data"
    assert response.diagnosis.debug_reason == (
        "data_gate/insufficient_price_data: fewer than 200 price bars available"
    )


def test_analyze_veto_case_reports_hard_veto_diagnosis(monkeypatch):
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("71"),
        sma_50=Decimal("95"),
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.2"),
        fcf=Decimal("1000000"),
        debt_to_equity=Decimal("0.5"),
        eps_trend=Decimal("0.1"),
        margins=Decimal("0.3"),
        raw_payload={},
    )
    earnings_event = EarningsEvent(
        security_id=1,
        report_date=date(2026, 2, 1),
        confirmed=False,
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=_build_bars(250),
        technical_feature=technical_feature,
        fundamental=fundamental,
        vix=Decimal("20"),
        earnings_event=earnings_event,
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.decision == "no_trade"
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "hard_veto"
    assert response.diagnosis.rule_id == "rsi_overbought"
    assert response.diagnosis.debug_reason == "hard_veto/rsi_overbought: rsi_14: 71.00 > 70 max"


def test_analyze_full_data_zero_score_explains_silent_no_trade(monkeypatch):
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("70"),
        sma_50=Decimal("105"),
        sma_200=Decimal("110"),
        volume_trend=Decimal("1.0"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.0"),
        fcf=Decimal("0"),
        debt_to_equity=Decimal("2.0"),
        eps_trend=Decimal("0.0"),
        margins=Decimal("0.1"),
        raw_payload={},
    )
    earnings_event = EarningsEvent(
        security_id=1,
        report_date=date(2026, 2, 1),
        confirmed=False,
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=_build_bars(250),
        technical_feature=technical_feature,
        fundamental=fundamental,
        vix=Decimal("30"),
        earnings_event=earnings_event,
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.decision == "no_trade"
    assert response.warnings == []
    assert response.confidence == 0.0
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"
    assert response.diagnosis.checklist_score == 0
    assert response.diagnosis.debug_reason == (
        "checklist/score_below_watchlist: score 0/11, missing: none"
    )


def test_analyze_passes_as_of_date_to_repository_queries(monkeypatch):
    today = date(2026, 2, 15)
    seen_as_of: dict[str, list[date | None]] = {
        "bars": [],
        "technical": [],
        "fundamental": [],
        "macro": [],
        "fx": [],
    }
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=today,
        rsi_14=Decimal("55"),
        sma_50=Decimal("95"),
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.2"),
        fcf=Decimal("1000000"),
        debt_to_equity=Decimal("0.5"),
        eps_trend=Decimal("0.1"),
        margins=Decimal("0.3"),
        raw_payload={},
    )
    bars = _build_bars(250, latest_bar_date=today)

    monkeypatch.setattr("app.services.analyzer.get_security", lambda symbol, engine=None: _active_security())
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_bars",
        lambda symbol, limit, engine=None, as_of_date=None: (
            seen_as_of["bars"].append(as_of_date) or list(reversed(bars))
        ),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_technical_feature",
        lambda symbol, engine=None, as_of_date=None: (
            seen_as_of["technical"].append(as_of_date) or technical_feature
        ),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_fundamental",
        lambda symbol, engine=None, as_of_date=None: (
            seen_as_of["fundamental"].append(as_of_date) or fundamental
        ),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_macro_daily",
        lambda engine=None, as_of_date=None: (
            seen_as_of["macro"].append(as_of_date) or SimpleNamespace(vix=Decimal("20"))
        ),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_eur_usd",
        lambda engine=None, as_of_date=None: (
            seen_as_of["fx"].append(as_of_date) or Decimal("1.10")
        ),
    )
    monkeypatch.setattr("app.services.analyzer.get_next_earnings_event", lambda symbol, on_or_after, engine=None: None)

    analyze("NVDA", today=today)

    assert seen_as_of["bars"] == [today]
    assert seen_as_of["technical"] == [today, today]
    assert seen_as_of["fundamental"] == [today, today]
    assert seen_as_of["macro"] == [today]
    assert seen_as_of["fx"] == [today]


def test_analyze_past_only_earnings_flags_no_upcoming_earnings(monkeypatch):
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("55"),
        sma_50=Decimal("95"),
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.2"),
        fcf=Decimal("1000000"),
        debt_to_equity=Decimal("0.5"),
        eps_trend=Decimal("0.1"),
        margins=Decimal("0.3"),
        raw_payload={},
    )
    past_earnings = EarningsEvent(
        security_id=1,
        report_date=date(2025, 11, 1),
        confirmed=True,
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=_build_bars(250),
        technical_feature=technical_feature,
        fundamental=fundamental,
        vix=Decimal("20"),
        earnings_event=past_earnings,
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert "no_earnings_data" in response.warnings
    assert response.diagnosis is not None
    assert "earnings" in response.diagnosis.missing_data
    assert "no_upcoming_earnings" in response.diagnosis.missing_data


def test_analyze_surfaces_no_vix_and_missing_metric_without_mutating_warnings(monkeypatch):
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("55"),
        sma_50=Decimal("95"),
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.2"),
        fcf=None,
        debt_to_equity=None,
        eps_trend=Decimal("0.1"),
        margins=None,
        raw_payload={},
    )
    earnings_event = EarningsEvent(
        security_id=1,
        report_date=date(2026, 2, 1),
        confirmed=True,
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=_build_bars(250),
        technical_feature=technical_feature,
        fundamental=fundamental,
        vix=None,
        earnings_event=earnings_event,
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.warnings == []
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"
    assert "no_vix" in response.diagnosis.missing_data
    assert "missing_metric:fcf" in response.diagnosis.missing_data
    assert "missing_metric:debt_to_equity" in response.diagnosis.missing_data
    assert "missing_metric:vix_calm" in response.diagnosis.missing_data


def test_analyze_veto_preserves_missing_data(monkeypatch):
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("75"),
        sma_50=Decimal("95"),
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=_build_bars(250),
        technical_feature=technical_feature,
        fundamental=None,
        vix=None,
        earnings_event=None,
    )

    response = analyze("NVDA", today=date(2026, 1, 1))

    assert response.diagnosis is not None
    assert response.diagnosis.stage == "hard_veto"
    assert "fundamentals" in response.diagnosis.missing_data
    assert "earnings" in response.diagnosis.missing_data
    assert "no_fundamental_snapshot" in response.diagnosis.missing_data
    assert "no_vix" in response.diagnosis.missing_data


def test_analyze_risk_downgrade_preserves_checklist_score_and_missing_data(monkeypatch):
    bars = []
    for index in range(250):
        close_val = Decimal("100") + (Decimal(index) * Decimal("0.05"))
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=date(2026, 1, 1) - timedelta(days=249 - index),
                open=close_val,
                high=close_val + Decimal("0.5"),
                low=close_val - Decimal("2"),
                close=close_val,
                volume=1_000_000,
            )
        )
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("55"),
        sma_50=Decimal("105"),
        sma_200=Decimal("100"),
        volume_trend=Decimal("1.5"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.25"),
        fcf=Decimal("1000000"),
        debt_to_equity=Decimal("0.4"),
        eps_trend=Decimal("0.2"),
        margins=Decimal("0.3"),
        raw_payload={},
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=_active_security(),
        bars=bars,
        technical_feature=technical_feature,
        fundamental=fundamental,
        vix=None,
        earnings_event=None,
    )

    monkeypatch.setenv("TP1_POLICY", "swing_high_60")
    get_settings.cache_clear()
    try:
        response = analyze("NVDA", today=date(2026, 1, 1))
    finally:
        monkeypatch.delenv("TP1_POLICY", raising=False)
        get_settings.cache_clear()

    assert response.decision == "watchlist"
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "risk_math"
    assert response.diagnosis.rule_id == "risk_reward_below_min"
    assert response.diagnosis.checklist_score == 10
    assert "earnings" in response.diagnosis.missing_data
    assert "no_vix" in response.diagnosis.missing_data
    assert "missing_metric:vix_calm" in response.diagnosis.missing_data


def _trade_ready_bars(today: date = date(2026, 1, 1)) -> list[PriceBar]:
    bars = _build_bars(250, latest_close=Decimal("100"), latest_bar_date=today)
    bars[-10] = PriceBar(
        security_id=1,
        bar_date=bars[-10].bar_date,
        open=Decimal("100"),
        high=Decimal("120"),
        low=Decimal("99"),
        close=Decimal("100"),
        volume=1_000_000,
    )
    return bars


def _trade_ready_inputs(today: date = date(2026, 1, 1)):
    technical_feature = TechnicalFeature(
        security_id=1,
        as_of_date=today,
        rsi_14=Decimal("55"),
        sma_50=Decimal("95"),
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    fundamental = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.25"),
        fcf=Decimal("1000000"),
        debt_to_equity=Decimal("0.4"),
        eps_trend=Decimal("0.2"),
        margins=Decimal("0.3"),
        raw_payload={},
    )
    earnings = EarningsEvent(security_id=1, report_date=today + timedelta(days=30), confirmed=True)
    return technical_feature, fundamental, earnings


def test_analyze_missing_fx_fails_closed_for_usd_and_bypasses_for_eur(monkeypatch):
    today = date(2026, 1, 1)
    tech, fund, earnings = _trade_ready_inputs(today)
    bars = _trade_ready_bars(today)

    _patch_analyzer_dependencies(
        monkeypatch,
        security=SimpleNamespace(id=1, is_active=True, currency="USD"),
        bars=bars,
        technical_feature=tech,
        fundamental=fund,
        vix=Decimal("18"),
        eur_usd=None,
        earnings_event=earnings,
    )
    usd_resp = analyze("NVDA", today=today)
    assert usd_resp.decision == "watchlist"
    assert "missing_fx_rate" in usd_resp.warnings
    assert usd_resp.diagnosis is not None
    assert usd_resp.diagnosis.stage == "risk_math"
    assert usd_resp.diagnosis.rule_id == "missing_fx_rate"
    assert usd_resp.shares is None
    assert usd_resp.account_size_eur is None

    _patch_analyzer_dependencies(
        monkeypatch,
        security=SimpleNamespace(id=1, is_active=True, currency="EUR"),
        bars=bars,
        technical_feature=tech,
        fundamental=fund,
        vix=Decimal("18"),
        eur_usd=None,
        earnings_event=earnings,
    )
    eur_resp = analyze("SAP", today=today)
    assert eur_resp.decision == "trade"
    assert eur_resp.fx_usd_per_eur == 1.0
    assert eur_resp.position_size_usd is None
    assert eur_resp.shares is not None and eur_resp.shares >= 1
    assert eur_resp.account_size_eur == float(get_settings().ACCOUNT_CAPITAL_EUR)


def test_analyze_request_forwards_sizing_overrides_and_persists_payload(monkeypatch):
    today = date(2026, 1, 1)
    tech, fund, earnings = _trade_ready_inputs(today)
    bars = _trade_ready_bars(today)
    saved_records = []

    _patch_analyzer_dependencies(
        monkeypatch,
        security=SimpleNamespace(id=1, is_active=True, currency="USD"),
        bars=bars,
        technical_feature=tech,
        fundamental=fund,
        vix=Decimal("18"),
        eur_usd=Decimal("1.10"),
        earnings_event=earnings,
    )
    monkeypatch.setattr(
        "app.services.analyzer.save_recommendation",
        lambda rec, engine=None: saved_records.append(rec) or rec,
    )

    resp = analyze_request(
        AnalyzeRequest(
            ticker="NVDA",
            as_of_date=today,
            account_size_eur=25000.0,
            risk_percentage=0.02,
            max_position_size_eur=1500.0,
        )
    )
    assert resp.decision == "trade"
    assert resp.shares is not None
    assert resp.position_size_eur is not None and resp.position_size_eur <= 1500.0
    assert resp.position_size_usd == pytest.approx(resp.shares * 102.0, abs=0.01)
    assert resp.fx_usd_per_eur == 1.1
    assert resp.account_size_eur == 25000.0
    assert len(saved_records) == 1
    payload = saved_records[0].full_payload
    assert payload["shares"] == resp.shares
    assert payload["position_size_usd"] == resp.position_size_usd
    assert payload["fx_usd_per_eur"] == 1.1
    assert payload["account_size_eur"] == 25000.0
    assert payload["risk_percentage"] == 0.02
    assert payload["max_position_size_eur"] == 1500.0


@pytest.mark.parametrize("sma_50_value", [Decimal("100"), Decimal("105"), None])
def test_analyze_caps_high_score_at_watchlist_when_not_above_sma50(monkeypatch, sma_50_value):
    today = date(2026, 1, 1)
    _, fund, earnings = _trade_ready_inputs(today)
    bars = _trade_ready_bars(today)
    tech = TechnicalFeature(
        security_id=1,
        as_of_date=today,
        rsi_14=Decimal("55"),
        sma_50=sma_50_value,
        sma_200=Decimal("90"),
        volume_trend=Decimal("1.2"),
    )
    _patch_analyzer_dependencies(
        monkeypatch,
        security=SimpleNamespace(id=1, is_active=True, currency="USD"),
        bars=bars,
        technical_feature=tech,
        fundamental=fund,
        vix=Decimal("18"),
        eur_usd=Decimal("1.10"),
        earnings_event=earnings,
    )

    resp = analyze("NVDA", today=today)

    assert resp.engine_version == "v1.rules.1"
    assert resp.decision == "watchlist"
    assert resp.warnings == []
    assert resp.confidence == pytest.approx(10 / 11, abs=0.01)
    assert resp.entry_range is None
    assert resp.shares is None
    assert resp.account_size_eur is None
    assert "account_size_eur" not in resp.model_dump()
    assert "below_sma50: close <= sma_50 or missing (capped at watchlist)" in resp.reasons
    assert resp.diagnosis is not None
    assert resp.diagnosis.stage == "checklist"
    assert resp.diagnosis.rule_id == "below_sma50"
    assert resp.diagnosis.checklist_score == 10
    assert resp.diagnosis.debug_reason.startswith("checklist/below_sma50:")
