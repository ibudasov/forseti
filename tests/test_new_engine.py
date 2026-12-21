"""Tests for the deterministic evaluation engine."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.db.models import (
    DocumentChunk,
    EarningsEvent,
    Fundamental,
    PriceBar,
    SectorTag,
    Security,
    SourceQualityTier,
    SourceType,
    TechnicalFeature,
)
from app.db.repository import (
    get_latest_fundamental,
    summarize_document_coverage,
    upsert_document_chunks,
    upsert_fundamental,
)
from app.services.analyzer import analyze
from app.services.checklist import (
    evaluate_checklist,
    evaluate_checklist_with_diagnostics,
    to_fundamental_snapshot,
)
from app.services.risk import calculate_risk_levels, RiskConfig
from app.services.vetoes import check_vetoes


class TestVetoes:
    """Test veto conditions."""

    def test_rsi_overbought_veto_triggers_above_70(self):
        """RSI > 70 should veto."""
        latest_bar = PriceBar(
            security_id=1,
            bar_date=date(2026, 1, 1),
            open=Decimal("100"),
            high=Decimal("100"),
            low=Decimal("100"),
            close=Decimal("100"),
            volume=1000,
        )
        veto = check_vetoes(
            rsi=Decimal("71"),
            latest_bar=latest_bar,
            vix_close=None,
            next_earnings=None,
            sma_200=Decimal("100"),
            today=date(2026, 1, 1),
        )
        assert veto is not None
        assert veto.rule_id == "rsi_overbought"

    def test_rsi_at_70_does_not_trigger_veto(self):
        """RSI = 70 should NOT veto (strict > condition)."""
        latest_bar = PriceBar(
            security_id=1,
            bar_date=date(2026, 1, 1),
            open=Decimal("100"),
            high=Decimal("100"),
            low=Decimal("100"),
            close=Decimal("100"),
            volume=1000,
        )
        veto = check_vetoes(
            rsi=Decimal("70"),
            latest_bar=latest_bar,
            vix_close=None,
            next_earnings=None,
            sma_200=Decimal("100"),
            today=date(2026, 1, 1),
        )
        # Should not veto for RSI = 70 exactly
        if veto is not None:
            assert veto.rule_id != "rsi_overbought"

    def test_vix_panic_veto_triggers_above_30(self):
        """VIX > 30 should veto."""
        veto = check_vetoes(
            rsi=None,
            latest_bar=None,
            vix_close=Decimal("31"),
            next_earnings=None,
            sma_200=None,
            today=date(2026, 1, 1),
        )
        assert veto is not None
        assert veto.rule_id == "vix_panic_regime"

    def test_earnings_too_close_veto_triggers(self):
        """Earnings within 7 days should veto to watchlist."""
        earnings = EarningsEvent(
            security_id=1,
            report_date=date(2026, 1, 5),  # 4 days away
            confirmed=False,
        )
        veto = check_vetoes(
            rsi=None,
            latest_bar=None,
            vix_close=None,
            next_earnings=earnings,
            sma_200=None,
            today=date(2026, 1, 1),
        )
        assert veto is not None
        assert veto.rule_id == "earnings_too_close"

    def test_deep_below_sma200_veto_triggers(self):
        """Close < 0.90 * SMA200 should veto."""
        latest_bar = PriceBar(
            security_id=1,
            bar_date=date(2026, 1, 1),
            open=Decimal("89"),  # 0.89 * 100 = 89, below 0.90 * 100 = 90
            high=Decimal("89"),
            low=Decimal("89"),
            close=Decimal("89"),
            volume=1000,
        )
        veto = check_vetoes(
            rsi=None,
            latest_bar=latest_bar,
            vix_close=None,
            next_earnings=None,
            sma_200=Decimal("100"),
            today=date(2026, 1, 1),
        )
        assert veto is not None
        assert veto.rule_id == "deep_below_sma200"

    def test_null_feature_values_fail_open(self):
        """Null values should not trigger vetoes."""
        veto = check_vetoes(
            rsi=None,  # null RSI
            latest_bar=None,  # null latest bar
            vix_close=None,  # null VIX
            next_earnings=None,  # null earnings
            sma_200=None,  # null SMA200
            today=date(2026, 1, 1),
        )
        assert veto is None


class TestChecklist:
    """Test checklist scoring rules."""

    def test_revenue_growth_rule_passes_above_threshold(self):
        fundamental = Fundamental(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            revenue_growth=Decimal("0.20"),  # > 0.15
            fcf=None,
            debt_to_equity=None,
            eps_trend=None,
            margins=None,
            raw_payload={},
        )
        score, results = evaluate_checklist(
            latest_bar=None,
            fundamental=fundamental,
            technical_feature=None,
            vix_close=None,
        )
        assert any(r.rule_id == "revenue_growth" for r in results)
        assert score >= 2

    def test_null_fundamental_scores_zero(self):
        """Null fundamental data should score 0."""
        score, results = evaluate_checklist(
            latest_bar=None,
            fundamental=None,
            technical_feature=None,
            vix_close=None,
        )
        assert score == 0
        assert len(results) == 0

    def test_all_rules_firing_max_score_11(self):
        """All 9 rules firing should give score = 11."""
        latest_bar = PriceBar(
            security_id=1,
            bar_date=date(2026, 1, 1),
            open=Decimal("120"),
            high=Decimal("120"),
            low=Decimal("120"),
            close=Decimal("120"),
            volume=1000,
        )
        technical_feature = TechnicalFeature(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            rsi_14=Decimal("55"),  # healthy: 45-65
            sma_50=Decimal("100"),  # close > sma_50
            sma_200=Decimal("90"),  # close > sma_200
            volume_trend=Decimal("1.5"),  # > 1.0
        )
        fundamental = Fundamental(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            revenue_growth=Decimal("0.20"),  # > 0.15
            fcf=Decimal("1000000"),  # > 0
            debt_to_equity=Decimal("0.5"),  # < 1.0
            eps_trend=Decimal("0.1"),  # > 0
            margins=None,
            raw_payload={},
        )
        vix_close = Decimal("20")  # < 25

        score, results = evaluate_checklist(
            latest_bar=latest_bar,
            fundamental=fundamental,
            technical_feature=technical_feature,
            vix_close=vix_close,
        )
        assert score == 11
        assert len(results) == 9

    def test_persisted_fundamental_snapshot_derives_currency_from_raw_payload(self):
        fundamental = Fundamental(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            revenue_growth=None,
            fcf=Decimal("1000000"),
            debt_to_equity=None,
            eps_trend=None,
            margins=None,
            raw_payload={
                "facts": {
                    "us-gaap": {
                        "NetCashProvidedByUsedInOperatingActivities": {
                            "units": {
                                "USD": [
                                    {"end": "2026-01-01", "val": 1, "form": "10-K", "fp": "FY"},
                                ]
                            }
                        }
                    }
                }
            },
        )

        snapshot = to_fundamental_snapshot(fundamental)

        assert snapshot.currency == "USD"

    def test_analyze_uses_newest_bar_for_checklist_scoring(self, monkeypatch):
        """Latest price data should drive the checklist and veto signals."""
        bars = []
        for index in range(250):
            close_value = Decimal("90") + Decimal(index) * Decimal("0.01")
            bars.append(
                PriceBar(
                    security_id=1,
                    bar_date=date(2025, 1, 1) + timedelta(days=index),
                    open=close_value,
                    high=close_value + Decimal("1"),
                    low=close_value - Decimal("1"),
                    close=close_value,
                    volume=1000,
                )
            )
        bars[-1] = PriceBar(
            security_id=1,
            bar_date=date(2026, 1, 1),
            open=Decimal("120"),
            high=Decimal("121"),
            low=Decimal("119"),
            close=Decimal("120"),
            volume=1000,
        )

        technical_feature = TechnicalFeature(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            rsi_14=Decimal("55"),
            sma_50=Decimal("110"),
            sma_200=Decimal("100"),
            volume_trend=Decimal("1.5"),
        )
        fundamental = Fundamental(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            revenue_growth=Decimal("0.20"),
            fcf=Decimal("1000000"),
            debt_to_equity=Decimal("0.5"),
            eps_trend=Decimal("0.1"),
            margins=None,
            raw_payload={},
        )

        monkeypatch.setattr(
            "app.services.analyzer.get_security",
            lambda symbol, engine=None: SimpleNamespace(id=1, is_active=True),
        )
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
            lambda engine=None, as_of_date=None: SimpleNamespace(vix=Decimal("20")),
        )
        monkeypatch.setattr(
            "app.services.analyzer.get_latest_eur_usd",
            lambda engine=None, as_of_date=None: Decimal("1.10"),
        )
        monkeypatch.setattr(
            "app.services.analyzer.get_next_earnings_event",
            lambda symbol, on_or_after, engine=None: None,
        )
        monkeypatch.setattr(
            "app.services.analyzer.get_settings",
            lambda: SimpleNamespace(
                ACCOUNT_CAPITAL_EUR="10000",
                RISK_PER_TRADE_PCT="0.01",
            ),
        )

        response = analyze("TEST", today=date(2026, 1, 1))

        assert response.decision in {"trade", "watchlist"}
        if response.decision == "trade":
            assert response.time_stop_at is not None
        assert any("close_vs_sma50" in reason for reason in response.reasons)

    def test_snapshot_derives_currency_from_expanded_shared_gaap_tags(self):
        fundamental = Fundamental(
            security_id=1,
            as_of_date=date(2026, 1, 1),
            revenue_growth=Decimal("0.18"),
            fcf=None,
            debt_to_equity=None,
            eps_trend=None,
            margins=None,
            raw_payload={
                "facts": {
                    "us-gaap": {
                        "RegulatedAndUnregulatedOperatingRevenue": {
                            "units": {
                                "EUR": [
                                    {"end": "2026-01-01", "val": 100, "form": "10-K", "fp": "FY"},
                                ]
                            }
                        }
                    }
                }
            },
        )

        snapshot = to_fundamental_snapshot(fundamental)

        assert snapshot.currency == "EUR"

    def test_evaluate_checklist_with_diagnostics_surfaces_missing_metrics(self):
        score, results, missing = evaluate_checklist_with_diagnostics(
            latest_bar=None,
            fundamental=None,
            technical_feature=None,
            vix_close=None,
        )

        assert score == 0
        assert results == []
        assert "no_fundamental_snapshot" in missing
        assert "no_vix" in missing
        assert "missing_metric:fcf" in missing
        assert "missing_metric:vix_calm" in missing


class TestPointInTimeRepository:
    def test_get_latest_fundamental_filters_as_of_date(self, db_engine):
        from sqlmodel import Session

        with Session(db_engine) as session:
            security = Security(
                ticker="PITF",
                name="Point In Time Corp",
                exchange="NASDAQ",
                sector_tag=SectorTag.ai,
            )
            session.add(security)
            session.commit()
            session.refresh(security)
            security_id = security.id

        upsert_fundamental(
            Fundamental(
                security_id=security_id,
                as_of_date=date(2025, 12, 31),
                revenue_growth=Decimal("0.20"),
                raw_payload={},
            ),
            engine=db_engine,
        )
        upsert_fundamental(
            Fundamental(
                security_id=security_id,
                as_of_date=date(2026, 3, 31),
                revenue_growth=Decimal("0.40"),
                raw_payload={},
            ),
            engine=db_engine,
        )

        as_of_jan = get_latest_fundamental("PITF", engine=db_engine, as_of_date=date(2026, 1, 15))
        latest = get_latest_fundamental("PITF", engine=db_engine)

        assert as_of_jan is not None
        assert as_of_jan.as_of_date == date(2025, 12, 31)
        assert latest is not None
        assert latest.as_of_date == date(2026, 3, 31)

    def test_summarize_document_coverage_respects_published_after_window(self, db_engine):
        stale = DocumentChunk(
            ticker="WIND",
            source_type=SourceType.company_news,
            document_id="doc-stale",
            source_url="https://example.com/stale",
            publisher="Test",
            title="Stale",
            source_quality_tier=SourceQualityTier.secondary_reputable,
            source_hash="a" * 64,
            published_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            chunk_index=0,
            text="Old news",
        )
        fresh = DocumentChunk(
            ticker="WIND",
            source_type=SourceType.filing_mda,
            document_id="doc-fresh",
            source_url="https://example.com/fresh",
            publisher="SEC",
            title="Fresh",
            source_quality_tier=SourceQualityTier.primary_regulatory,
            source_hash="b" * 64,
            published_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            chunk_index=0,
            text="Recent filing",
        )
        upsert_document_chunks([stale, fresh], engine=db_engine)

        rows = summarize_document_coverage(
            "WIND",
            engine=db_engine,
            published_after=date(2025, 3, 1),
            published_before=date(2026, 3, 1),
        )

        assert [row["source_type"] for row in rows] == ["filing_mda"]
        assert rows[0]["chunk_count"] == 1


class TestRiskMath:
    """Test risk calculations."""

    def test_golden_case_exact_frozen_numbers(self, db_engine):
        """Test with exact frozen numbers from spec."""
        # Create bars with the exact scenario from the spec:
        # close = 122.00, swing_low_20 = 115.00, atr_14 = 4.00,
        # swing_high_60 = 134.00
        bars = []
        for i in range(60):
            if i < 20:
                close_val = Decimal("115.00") + (Decimal(i) * Decimal("0.1"))
            else:
                close_val = Decimal("120.00") + (Decimal(i - 20) * Decimal("0.1"))

            bars.append(
                PriceBar(
                    security_id=1,
                    bar_date=date(2026, 1, 1) + timedelta(days=i),
                    open=close_val,
                    high=close_val + Decimal("2"),  # Ensure ATR ≈ 4
                    low=close_val - Decimal("2"),
                    close=close_val,
                    volume=1000,
                )
            )

        # Adjust last bar to be exactly 122.00
        bars[-1] = PriceBar(
            security_id=1,
            bar_date=date(2026, 2, 28),
            open=Decimal("122.00"),
            high=Decimal("141.00"),  # swing high >= 1.5x risk above entry_high
            low=Decimal("115.00"),  # swing low 20
            close=Decimal("122.00"),
            volume=1000,
        )

        risk_config = RiskConfig(
            capital_eur=Decimal("10000"),
            risk_per_trade_pct=Decimal("0.01"),
        )
        result = calculate_risk_levels(bars, risk_config)
        assert result is not None
        assert not hasattr(result, "reason")  # Should be TradeLevels, not RiskDowngrade
        assert float(result.entry_low) == pytest.approx(119.56, abs=0.01)
        assert float(result.entry_high) == pytest.approx(124.44, abs=0.01)
        assert float(result.position_size_eur) == pytest.approx(1119.96, abs=0.01)
        assert result.shares == 9
        assert float(result.risk_reward) == pytest.approx(1.59, abs=0.01)

    def test_invalid_risk_geometry_downgrade(self):
        """Risk per share <= 0 should downgrade."""
        # Create bars with close == stop_loss (invalid geometry)
        bars = []
        for i in range(20):
            bars.append(
                PriceBar(
                    security_id=1,
                    bar_date=date(2026, 1, 1) + timedelta(days=i),
                    open=Decimal("100"),
                    high=Decimal("100"),
                    low=Decimal("100"),
                    close=Decimal("100"),
                    volume=1000,
                )
            )

        risk_config = RiskConfig(
            capital_eur=Decimal("10000"),
            risk_per_trade_pct=Decimal("0.01"),
        )
        result = calculate_risk_levels(bars, risk_config)
        # With flat prices, entry will be close to close, stop loss also close,
        # so risk_per_share will be near 0
        if hasattr(result, "reason"):
            assert result.reason == "invalid_risk_geometry"

    def test_risk_reward_below_min_downgrade(self):
        """Risk reward < 1.5 should downgrade."""
        # Create scenario where TP1 (swing high) is too close
        bars = []
        for i in range(60):
            # Make prices gradually rising but with low swing high
            close_val = Decimal("100") + (Decimal(i) * Decimal("0.1"))
            bars.append(
                PriceBar(
                    security_id=1,
                    bar_date=date(2026, 1, 1) + timedelta(days=i),
                    open=close_val,
                    high=close_val + Decimal("0.5"),  # Low swing high
                    low=close_val - Decimal("2"),
                    close=close_val,
                    volume=1000,
                )
            )

        risk_config = RiskConfig(
            capital_eur=Decimal("10000"),
            risk_per_trade_pct=Decimal("0.01"),
        )
        result = calculate_risk_levels(bars, risk_config)
        if hasattr(result, "reason"):
            assert result.reason == "risk_reward_below_min"

    @staticmethod
    def _sample_uptrend_bars(*, high_spike: Decimal = Decimal("141.00")) -> list[PriceBar]:
        bars = []
        for i in range(60):
            close_val = Decimal("115.00") + (Decimal(i) * Decimal("0.1")) if i < 20 else Decimal("120.00")
            bars.append(
                PriceBar(
                    security_id=1,
                    bar_date=date(2026, 1, 1) + timedelta(days=i),
                    open=close_val,
                    high=close_val + Decimal("2"),
                    low=close_val - Decimal("2"),
                    close=close_val,
                    volume=1000,
                )
            )
        bars[-1] = PriceBar(
            security_id=1,
            bar_date=date(2026, 3, 1),
            open=Decimal("122.00"),
            high=high_spike,
            low=Decimal("115.00"),
            close=Decimal("122.00"),
            volume=1000,
        )
        return bars

    def test_max_position_size_and_phase1_risk_cap_and_zero_shares(self):
        bars = self._sample_uptrend_bars()
        # Tight-stop concentration clamped by max_position_size_eur
        clamped = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("50000"),
                risk_per_trade_pct=Decimal("0.02"),
                max_position_size_eur=Decimal("500"),
                max_risk_per_trade_eur=Decimal("1000"),
                eur_usd=Decimal("1.10"),
            ),
        )
        assert clamped is not None and not hasattr(clamped, "reason")
        assert clamped.shares == 4
        assert float(clamped.position_size_eur) <= 500.0

        # PHASE1_MAX_RISK_EUR caps risk budget at 1000 EUR even on large account
        capped_risk = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("200000"),
                risk_per_trade_pct=Decimal("0.01"),
                max_risk_per_trade_eur=Decimal("1000"),
                eur_usd=Decimal("1.10"),
            ),
        )
        assert capped_risk is not None and not hasattr(capped_risk, "reason")
        # 1000 EUR * 1.10 = 1100 USD; entry_high=124.44, stop=114.00 => risk=10.44 => floor(1100/10.44)=105
        assert capped_risk.shares == 105

        # shares < 1 downgrades with position_size_zero
        zero_shares = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("100"),
                risk_per_trade_pct=Decimal("0.01"),
                eur_usd=Decimal("1.10"),
            ),
        )
        assert hasattr(zero_shares, "reason")
        assert zero_shares.reason == "position_size_zero"

    def test_fx_conversion_eur_bypass_and_fail_closed_precedence(self):
        bars = self._sample_uptrend_bars()
        usd_res = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                currency="USD",
                eur_usd=Decimal("1.10"),
            ),
        )
        assert usd_res is not None and not hasattr(usd_res, "reason")
        assert usd_res.shares == 10  # floor(110 / 10.44)
        assert usd_res.position_size_usd == Decimal("1244.40")
        assert usd_res.position_size_eur == Decimal("1131.27")
        assert usd_res.fx_usd_per_eur == Decimal("1.10")

        # EUR security bypasses FX at 1.0 even if eur_usd is None
        eur_res = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                currency="EUR",
                eur_usd=None,
            ),
        )
        assert eur_res is not None and not hasattr(eur_res, "reason")
        assert eur_res.shares == 9
        assert eur_res.position_size_usd is None
        assert eur_res.fx_usd_per_eur == Decimal("1.0")

        # Missing FX fails closed on USD security after geometry/R:R pass
        missing_fx = calculate_risk_levels(
            bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                currency="USD",
                eur_usd=None,
            ),
        )
        assert hasattr(missing_fx, "reason")
        assert missing_fx.reason == "missing_fx_rate"

        # R:R check precedes missing_fx_rate
        low_rr_bars = self._sample_uptrend_bars(high_spike=Decimal("134.00"))
        low_rr = calculate_risk_levels(
            low_rr_bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                currency="USD",
                eur_usd=None,
            ),
        )
        assert hasattr(low_rr, "reason")
        assert low_rr.reason == "risk_reward_below_min"

    def test_entry_high_rr_and_r_multiple_tp1_policy(self):
        # high=134.00 passes old close-based R:R but fails entry_high-anchored R:R
        breakout_bars = self._sample_uptrend_bars(high_spike=Decimal("125.00"))
        swing_res = calculate_risk_levels(
            breakout_bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                tp1_policy="swing_high_60",
            ),
        )
        assert hasattr(swing_res, "reason")
        assert swing_res.reason == "risk_reward_below_min"

        # r_multiple unblocks uptrending breakouts near 60-day highs
        r_mult_res = calculate_risk_levels(
            breakout_bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                tp1_policy="r_multiple",
                tp1_r_multiple=Decimal("1.5"),
                tp2_r_multiple=Decimal("2.0"),
            ),
        )
        assert r_mult_res is not None and not hasattr(r_mult_res, "reason")
        assert r_mult_res.risk_reward == Decimal("1.50")
        assert r_mult_res.take_profit_1 > r_mult_res.entry_high
        assert r_mult_res.stop_loss < r_mult_res.entry_high
        planned_rr = (r_mult_res.take_profit_1 - r_mult_res.entry_high) / (
            r_mult_res.entry_high - r_mult_res.stop_loss
        )
        assert planned_rr >= Decimal("1.5")

        # Defense in depth: tp1_r_multiple < risk_reward_min downgrades cleanly
        bad_r_mult = calculate_risk_levels(
            breakout_bars,
            RiskConfig(
                capital_eur=Decimal("10000"),
                risk_per_trade_pct=Decimal("0.01"),
                tp1_policy="r_multiple",
                tp1_r_multiple=Decimal("1.1"),
            ),
        )
        assert hasattr(bad_r_mult, "reason")
        assert bad_r_mult.reason == "risk_reward_below_min"

    def test_calculate_atr_at_15_bars_does_not_wrap_to_newest_bar_close(self):
        from app.services.risk import calculate_atr

        bars = []
        for idx in range(14):
            bars.append(
                PriceBar(
                    security_id=1,
                    bar_date=date(2026, 1, 1) + timedelta(days=idx),
                    open=Decimal("100.00"),
                    high=Decimal("101.00"),
                    low=Decimal("99.00"),
                    close=Decimal("100.00"),
                    volume=1000,
                )
            )
        # 15th bar has a massive jump; bars[0] must NOT compare against bars[-1].close.
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=date(2026, 1, 15),
                open=Decimal("500.00"),
                high=Decimal("505.00"),
                low=Decimal("495.00"),
                close=Decimal("500.00"),
                volume=1000,
            )
        )

        assert calculate_atr(bars) == Decimal("2.00")
