"""Integration and invariant tests for batched universe diagnostics coverage."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import event
from sqlmodel import Session

from app.db.models import (
    DocumentChunk,
    EarningsEvent,
    Fundamental,
    FundamentalObservation,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    SourceQualityTier,
    SourceType,
    TechnicalFeature,
)
from app.db.repository import (
    count_document_chunks,
    count_earnings_events,
    count_price_bars,
    get_latest_bars,
    get_latest_fundamental,
    get_latest_macro_daily,
    get_latest_technical_feature,
    get_next_earnings_event,
)
from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.services.universe_diagnostics import build_universe_diagnostics


def _add_bars(
    session: Session,
    security_id: int,
    start_date: date,
    count: int,
) -> None:
    session.add_all(
        [
            PriceBar(
                security_id=security_id,
                bar_date=start_date + timedelta(days=offset),
                open=Decimal("100.0"),
                high=Decimal("102.0"),
                low=Decimal("99.0"),
                close=Decimal("101.0"),
                volume=100_000,
            )
            for offset in range(count)
        ]
    )


def _add_chunk(session: Session, ticker: str, suffix: str) -> None:
    session.add(
        DocumentChunk(
            ticker=ticker,
            source_type=SourceType.company_news,
            document_id=f"doc:{ticker}:{suffix}",
            source_url=f"https://example.invalid/{ticker}/{suffix}",
            publisher="Example Wire",
            title=f"{ticker} update {suffix}",
            source_quality_tier=SourceQualityTier.secondary_reputable,
            source_hash=f"hash-{ticker}-{suffix}",
            published_at=datetime(2026, 1, 5, tzinfo=timezone.utc),
            chunk_index=0,
            text=f"{ticker} chunk {suffix}",
        )
    )


def _seed_parity_universe(db_engine, today: date) -> None:
    with Session(db_engine) as session:
        full = Security(ticker="FULL200", name="Full 200", exchange="NASDAQ", sector_tag=SectorTag.ai)
        pit_inelig = Security(ticker="PITINEL", name="PIT Ineligible", exchange="NYSE", sector_tag=SectorTag.ai)
        leg_fund = Security(ticker="LEGFUND", name="Legacy Fund", exchange="NYSE", sector_tag=SectorTag.ai)
        inactive = Security(
            ticker="DEAD1",
            name="Inactive Corp",
            exchange="NYSE",
            sector_tag=SectorTag.ai,
            is_active=False,
        )
        session.add_all([full, pit_inelig, leg_fund, inactive])
        session.commit()
        for sec in (full, pit_inelig, leg_fund, inactive):
            session.refresh(sec)

        assert full.id is not None
        assert pit_inelig.id is not None
        assert leg_fund.id is not None
        assert inactive.id is not None

        # FULL200: 205 bars extending beyond historical `today`
        _add_bars(session, full.id, today - timedelta(days=199), 205)
        # PITINEL: < 200 bars
        _add_bars(session, pit_inelig.id, today - timedelta(days=4), 5)
        # DEAD1 (inactive): 205 bars, should be excluded
        _add_bars(session, inactive.id, today - timedelta(days=204), 205)

        session.add_all(
            [
                TechnicalFeature(
                    security_id=full.id,
                    as_of_date=today - timedelta(days=10),
                    rsi_14=Decimal("50.0"),
                ),
                TechnicalFeature(
                    security_id=full.id,
                    as_of_date=today,
                    rsi_14=Decimal("55.0"),
                ),
                TechnicalFeature(
                    security_id=inactive.id,
                    as_of_date=today,
                    rsi_14=Decimal("60.0"),
                ),
                # Legacy fundamentals for FULL200 (superseded by FundamentalObservation)
                Fundamental(
                    security_id=full.id,
                    as_of_date=date(2025, 6, 30),
                    revenue_growth=Decimal("0.10"),
                    raw_payload={},
                ),
                # FULL200 PIT observations: FY vs Q4 on same period_end, plus older Q3
                FundamentalObservation(
                    security_id=full.id,
                    metric_name="revenue_growth_yoy",
                    value=Decimal("0.20"),
                    period_start=date(2025, 7, 1),
                    period_end=date(2025, 9, 30),
                    fiscal_period="Q3",
                    form_type="10-Q",
                    filed_at=date(2025, 11, 1),
                    source_concept="us-gaap:Revenues",
                    source_url="https://sec.invalid/q3",
                ),
                FundamentalObservation(
                    security_id=full.id,
                    metric_name="revenue_growth_yoy",
                    value=Decimal("0.25"),
                    period_start=date(2025, 10, 1),
                    period_end=date(2025, 12, 31),
                    fiscal_period="Q4",
                    form_type="10-Q",
                    filed_at=date(2026, 2, 1),
                    source_concept="us-gaap:Revenues",
                    source_url="https://sec.invalid/q4",
                ),
                FundamentalObservation(
                    security_id=full.id,
                    metric_name="free_cash_flow",
                    value=Decimal("1000000"),
                    period_start=date(2025, 1, 1),
                    period_end=date(2025, 12, 31),
                    fiscal_period="FY",
                    form_type="10-K",
                    filed_at=date(2026, 2, 15),
                    source_concept="us-gaap:FreeCashFlow",
                    source_url="https://sec.invalid/fy",
                ),
                # PITINEL: legacy Fundamental exists, but projected observation has ineligible fiscal_period
                Fundamental(
                    security_id=pit_inelig.id,
                    as_of_date=date(2025, 12, 31),
                    revenue_growth=Decimal("0.15"),
                    raw_payload={},
                ),
                FundamentalObservation(
                    security_id=pit_inelig.id,
                    metric_name="net_margin",
                    value=Decimal("0.18"),
                    period_start=date(2025, 1, 1),
                    period_end=date(2025, 12, 31),
                    fiscal_period="TTM",
                    form_type="10-K",
                    filed_at=date(2026, 2, 1),
                    source_concept="us-gaap:ProfitLoss",
                    source_url="https://sec.invalid/ttm",
                ),
                # LEGFUND: legacy Fundamental rows + unprojected observation -> falls back to Fundamental
                Fundamental(
                    security_id=leg_fund.id,
                    as_of_date=date(2025, 9, 30),
                    revenue_growth=Decimal("0.12"),
                    raw_payload={},
                ),
                Fundamental(
                    security_id=leg_fund.id,
                    as_of_date=date(2025, 12, 15),
                    revenue_growth=Decimal("0.14"),
                    raw_payload={},
                ),
                FundamentalObservation(
                    security_id=leg_fund.id,
                    metric_name="unprojected_custom_metric",
                    value=Decimal("42.0"),
                    period_start=date(2025, 1, 1),
                    period_end=date(2026, 1, 1),
                    fiscal_period="FY",
                    form_type="10-K",
                    filed_at=date(2026, 2, 1),
                    source_concept="custom:Metric",
                    source_url="https://sec.invalid/custom",
                ),
                # Inactive security fundamental
                Fundamental(
                    security_id=inactive.id,
                    as_of_date=date(2025, 12, 31),
                    revenue_growth=Decimal("0.20"),
                    raw_payload={},
                ),
                # Earnings: past + 2 future for FULL200, past-only for PITINEL
                EarningsEvent(security_id=full.id, report_date=today - timedelta(days=10), confirmed=True),
                EarningsEvent(security_id=full.id, report_date=today + timedelta(days=10), confirmed=True),
                EarningsEvent(security_id=full.id, report_date=today + timedelta(days=30), confirmed=False),
                EarningsEvent(security_id=pit_inelig.id, report_date=today - timedelta(days=5), confirmed=True),
                EarningsEvent(security_id=inactive.id, report_date=today + timedelta(days=5), confirmed=True),
                # MacroDaily: latest row has vix=None, earlier row has vix populated
                MacroDaily(obs_date=today - timedelta(days=1), vix=Decimal("18.500"), eur_usd=Decimal("1.10")),
                MacroDaily(obs_date=today, vix=None, eur_usd=Decimal("1.11")),
            ]
        )
        _add_chunk(session, "FULL200", "1")
        _add_chunk(session, "FULL200", "2")
        _add_chunk(session, "full200", "lower")
        _add_chunk(session, " FULL200 ", "padded")
        _add_chunk(session, "PITINEL", "1")
        _add_chunk(session, "DEAD1", "1")
        session.commit()


def test_build_universe_diagnostics_coverage_and_pit_parity(db_engine) -> None:
    today = date(2026, 3, 15)
    _seed_parity_universe(db_engine, today)

    result = build_universe_diagnostics(engine=db_engine, today=today)

    assert result.universe_size == 3
    assert [item.ticker for item in result.items] == ["FULL200", "LEGFUND", "PITINEL"]

    macro = get_latest_macro_daily(engine=db_engine)
    assert macro is not None
    assert result.coverage.latest_macro_daily_date == macro.obs_date == today - timedelta(days=1)
    assert result.coverage.tickers_with_price_bars == 2
    assert result.coverage.tickers_with_200_bars == 1
    assert result.coverage.tickers_with_technical_features == 1
    assert result.coverage.tickers_with_fundamentals == 2
    assert result.coverage.tickers_with_earnings_events == 2
    assert result.coverage.tickers_with_document_chunks == 2

    items_by_ticker = {item.ticker: item for item in result.items}
    for ticker, item in items_by_ticker.items():
        expected_bars = get_latest_bars(ticker, 1, engine=db_engine)
        expected_latest_bar = expected_bars[0].bar_date if expected_bars else None
        expected_tech = get_latest_technical_feature(ticker, engine=db_engine)
        expected_fund = get_latest_fundamental(ticker, engine=db_engine)
        expected_next_earnings = get_next_earnings_event(ticker, today, engine=db_engine)

        assert item.price_bar_count == count_price_bars(ticker, engine=db_engine)
        assert item.latest_bar_date == expected_latest_bar
        assert item.price_age_days == ((today - expected_latest_bar).days if expected_latest_bar else None)
        assert item.has_technical_features is (expected_tech is not None)
        assert item.technical_as_of == (expected_tech.as_of_date if expected_tech else None)
        assert item.has_fundamentals is (expected_fund is not None)
        assert item.fundamental_as_of == (expected_fund.as_of_date if expected_fund else None)
        assert item.earnings_event_count == count_earnings_events(ticker, engine=db_engine)
        assert item.next_earnings_date == (expected_next_earnings.report_date if expected_next_earnings else None)
        assert item.document_chunk_count == count_document_chunks(ticker, engine=db_engine)

    # Specific PIT / historical-today assertions
    assert items_by_ticker["FULL200"].price_bar_count == 205
    assert items_by_ticker["FULL200"].latest_bar_date == today + timedelta(days=5)
    assert items_by_ticker["FULL200"].price_age_days == -5
    assert items_by_ticker["FULL200"].fundamental_as_of == date(2025, 12, 31)
    assert items_by_ticker["FULL200"].next_earnings_date == today + timedelta(days=10)
    assert items_by_ticker["PITINEL"].has_fundamentals is False
    assert items_by_ticker["PITINEL"].fundamental_as_of is None
    assert items_by_ticker["PITINEL"].earnings_event_count == 1
    assert items_by_ticker["PITINEL"].next_earnings_date is None
    assert items_by_ticker["LEGFUND"].has_fundamentals is True
    assert items_by_ticker["LEGFUND"].fundamental_as_of == date(2025, 12, 15)


def test_build_universe_diagnostics_empty_universe_still_reads_macro(db_engine) -> None:
    macro_date = date(2026, 4, 1)
    with Session(db_engine) as session:
        session.add(
            Security(
                ticker="DEAD1",
                name="Dead",
                exchange="NYSE",
                sector_tag=SectorTag.ai,
                is_active=False,
            )
        )
        session.add(MacroDaily(obs_date=macro_date, vix=Decimal("20.0")))
        session.commit()

    result = build_universe_diagnostics(engine=db_engine, today=macro_date)

    assert result.universe_size == 0
    assert result.items == []
    assert result.coverage.latest_macro_daily_date == macro_date
    assert result.coverage.tickers_with_price_bars == 0


def _seed_batch_tickers(db_engine, tickers: list[str], today: date) -> None:
    with Session(db_engine) as session:
        securities = [
            Security(ticker=ticker, name=f"Name {ticker}", exchange="NASDAQ", sector_tag=SectorTag.ai)
            for ticker in tickers
        ]
        session.add_all(securities)
        session.commit()
        for sec in securities:
            session.refresh(sec)
            assert sec.id is not None
            _add_bars(session, sec.id, today - timedelta(days=2), 3)
            session.add(TechnicalFeature(security_id=sec.id, as_of_date=today, rsi_14=Decimal("52.0")))
            session.add(
                Fundamental(
                    security_id=sec.id,
                    as_of_date=today - timedelta(days=10),
                    revenue_growth=Decimal("0.15"),
                    raw_payload={},
                )
            )
            session.add(EarningsEvent(security_id=sec.id, report_date=today + timedelta(days=14), confirmed=True))
            _add_chunk(session, sec.ticker, "1")
        session.commit()


def _count_queries_for_diagnostics(db_engine, today: date, monkeypatch) -> int:
    def fake_analyze(ticker: str, engine=None, today=None) -> AnalyzeResponse:
        return AnalyzeResponse(
            ticker=ticker,
            decision="watchlist",
            confidence=0.5,
            reasons=["stub"],
            warnings=[],
            engine_version="v1.rules.1",
            trace_id="",
            diagnosis=DecisionDiagnosis(
                stage="data_gate",
                rule_id="insufficient_price_data",
                detail="stub",
                debug_reason="data_gate/insufficient_price_data: stub",
            ),
        )

    monkeypatch.setattr("app.services.universe_diagnostics.analyze", fake_analyze)

    executed_sql: list[str] = []

    def before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        if statement.strip().upper() != "SELECT 1":
            executed_sql.append(statement)

    event.listen(db_engine, "before_cursor_execute", before_cursor_execute)
    try:
        build_universe_diagnostics(engine=db_engine, today=today)
    finally:
        event.remove(db_engine, "before_cursor_execute", before_cursor_execute)
    return len(executed_sql)


def test_build_universe_diagnostics_executes_constant_queries_independent_of_universe_size(
    db_engine,
    monkeypatch,
) -> None:
    today = date(2026, 4, 15)
    _seed_batch_tickers(db_engine, ["AAA", "BBB"], today)
    small_count = _count_queries_for_diagnostics(db_engine, today, monkeypatch)

    _seed_batch_tickers(
        db_engine,
        ["CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ"],
        today,
    )
    large_count = _count_queries_for_diagnostics(db_engine, today, monkeypatch)

    # 1 list_active_securities + 1 get_latest_macro_daily + 6 coverage preload queries = 8
    assert small_count == 8
    assert large_count == 8


def test_build_universe_diagnostics_preserves_coverage_when_analyze_raises(
    db_engine,
    monkeypatch,
) -> None:
    today = date(2026, 4, 15)
    _seed_batch_tickers(db_engine, ["BOOM", "GOOD"], today)

    def fake_analyze(ticker: str, engine=None, today=None) -> AnalyzeResponse:
        if ticker == "BOOM":
            raise RuntimeError("boom detail\nsecond line")
        return AnalyzeResponse(
            ticker=ticker,
            decision="trade",
            confidence=0.9,
            reasons=["ok"],
            warnings=[],
            engine_version="v1.rules.1",
            trace_id="",
            diagnosis=DecisionDiagnosis(
                stage="checklist",
                rule_id="checklist_passed",
                detail="score 10/11",
                checklist_score=10,
                debug_reason="checklist/checklist_passed: score 10/11",
            ),
        )

    monkeypatch.setattr("app.services.universe_diagnostics.analyze", fake_analyze)

    result = build_universe_diagnostics(engine=db_engine, today=today)

    assert result.universe_size == 2
    assert result.coverage.tickers_with_price_bars == 2
    assert result.coverage.tickers_with_technical_features == 2
    assert result.coverage.tickers_with_fundamentals == 2
    assert result.coverage.tickers_with_earnings_events == 2
    assert result.coverage.tickers_with_document_chunks == 2
    assert result.blocked_by["errors"] == 1
    assert result.blocked_by["passed"] == 1

    boom_item = next(item for item in result.items if item.ticker == "BOOM")
    assert boom_item.decision == "error"
    assert boom_item.debug_reason == "error/RuntimeError: boom detail"
    assert boom_item.price_bar_count == 3
    assert boom_item.has_technical_features is True
    assert boom_item.has_fundamentals is True
    assert boom_item.earnings_event_count == 1
    assert boom_item.next_earnings_date == today + timedelta(days=14)
    assert boom_item.document_chunk_count == 1
