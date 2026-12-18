from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session, select

from app.db.models import (
    EarningsEvent,
    Fundamental,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    TechnicalFeature,
)
from app.db.repository import (
    upsert_earnings_event,
    upsert_fundamental,
    upsert_macro_daily_rows,
    upsert_price_bars,
    upsert_technical_feature,
)
from app.ingestion.universe import seed_universe
from app.main import app, get_analysis_engine
from app.services.analyzer import analyze
from app.services.checklist import evaluate_checklist_with_diagnostics
from app.services.vetoes import check_vetoes
from tests.fixtures.golden.price_series import build_trade_ready_series


@pytest.fixture
def db_client(db_engine):
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _seed_identical_market_data(
    db_engine,
    *,
    ticker: str,
    as_of: date,
    rsi_14: str,
    sma_50: str,
    sma_200: str,
    vix: str,
) -> tuple[PriceBar, Fundamental, TechnicalFeature, EarningsEvent]:
    with Session(db_engine) as session:
        security = session.exec(select(Security).where(Security.ticker == ticker)).one()
        security_id = security.id

    series = build_trade_ready_series(bars=250, start=100.0, end_date=as_of)
    bars = [
        PriceBar(
            security_id=security_id,
            bar_date=date.fromisoformat(str(bar["bar_date"])),
            open=Decimal(str(bar["open"])),
            high=Decimal(str(bar["high"])),
            low=Decimal(str(bar["low"])),
            close=Decimal(str(bar["close"])),
            volume=int(str(bar["volume"])),
        )
        for bar in series
    ]
    upsert_price_bars(bars, engine=db_engine)

    technical = TechnicalFeature(
        security_id=security_id,
        as_of_date=as_of,
        rsi_14=Decimal(rsi_14),
        sma_50=Decimal(sma_50),
        sma_200=Decimal(sma_200),
        volume_trend=Decimal("1.120000"),
    )
    upsert_technical_feature(technical, engine=db_engine)

    fundamental = Fundamental(
        security_id=security_id,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.320000"),
        fcf=Decimal("21000000.0000"),
        debt_to_equity=Decimal("0.400000"),
        eps_trend=Decimal("0.180000"),
        margins=Decimal("0.290000"),
        raw_payload={},
    )
    upsert_fundamental(fundamental, engine=db_engine)

    upsert_macro_daily_rows(
        [MacroDaily(obs_date=as_of, vix=Decimal(vix), eur_usd=Decimal("1.10"))],
        engine=db_engine,
    )

    earnings = EarningsEvent(
        security_id=security_id,
        report_date=as_of + timedelta(days=30),
        confirmed=False,
    )
    upsert_earnings_event(earnings, engine=db_engine)
    return bars[-1], fundamental, technical, earnings


def test_e2e_seed_universe_and_get_universe_returns_43_with_8_neocloud(db_client, db_engine):
    assert seed_universe(db_engine) == 43
    assert seed_universe(db_engine) == 0

    response = db_client.get("/universe")
    assert response.status_code == 200
    body = response.json()
    assert body["universe_size"] == 43
    neocloud_items = [item for item in body["items"] if item["sector_tag"] == SectorTag.neocloud.value]
    assert len(neocloud_items) == 8
    assert {item["ticker"] for item in neocloud_items} == {
        "CRWV",
        "NBIS",
        "WYFI",
        "IREN",
        "APLD",
        "CORZ",
        "WULF",
        "CIFR",
    }


@pytest.mark.parametrize("ticker", ["CRWV", "NBIS"])
def test_e2e_missing_data_on_neocloud_ticker_produces_no_trade(db_client, db_engine, ticker):
    seed_universe(db_engine)

    response = db_client.post("/analyze", json={"ticker": ticker, "as_of_date": "2026-04-15"})

    assert response.status_code == 200
    body = response.json()
    assert body["ticker"] == ticker
    assert body["decision"] == "no_trade"
    assert body["warnings"] == ["no_price_data"]
    assert body["diagnosis"]["stage"] == "data_gate"
    assert body["diagnosis"]["rule_id"] == "no_price_data"


@pytest.mark.parametrize(
    ("rsi_14", "sma_50", "sma_200", "vix", "expected_decision"),
    [
        ("55.0000", "168.0000", "140.0000", "19.000", "trade"),
        ("75.0000", "168.0000", "140.0000", "19.000", "no_trade"),
    ],
)
def test_e2e_sector_agnostic_parity_between_neocloud_and_ai(
    db_engine,
    rsi_14,
    sma_50,
    sma_200,
    vix,
    expected_decision,
):
    seed_universe(db_engine)
    as_of = date(2026, 4, 15)

    crwv_inputs = _seed_identical_market_data(
        db_engine,
        ticker="CRWV",
        as_of=as_of,
        rsi_14=rsi_14,
        sma_50=sma_50,
        sma_200=sma_200,
        vix=vix,
    )
    nvda_inputs = _seed_identical_market_data(
        db_engine,
        ticker="NVDA",
        as_of=as_of,
        rsi_14=rsi_14,
        sma_50=sma_50,
        sma_200=sma_200,
        vix=vix,
    )

    crwv_resp = analyze("CRWV", engine=db_engine, today=as_of)
    nvda_resp = analyze("NVDA", engine=db_engine, today=as_of)

    assert crwv_resp.decision == expected_decision
    assert crwv_resp.decision == nvda_resp.decision
    assert crwv_resp.reasons == nvda_resp.reasons
    assert crwv_resp.warnings == nvda_resp.warnings
    assert crwv_resp.entry_range == nvda_resp.entry_range
    assert crwv_resp.stop_loss == nvda_resp.stop_loss
    assert crwv_resp.take_profit == nvda_resp.take_profit
    assert crwv_resp.risk_reward == nvda_resp.risk_reward
    assert crwv_resp.position_size_eur == nvda_resp.position_size_eur
    assert crwv_resp.confidence == nvda_resp.confidence
    assert crwv_resp.diagnosis == nvda_resp.diagnosis

    crwv_checklist = evaluate_checklist_with_diagnostics(
        crwv_inputs[0], crwv_inputs[1], crwv_inputs[2], Decimal(vix)
    )
    nvda_checklist = evaluate_checklist_with_diagnostics(
        nvda_inputs[0], nvda_inputs[1], nvda_inputs[2], Decimal(vix)
    )
    assert crwv_checklist == nvda_checklist

    crwv_veto = check_vetoes(
        crwv_inputs[2].rsi_14, crwv_inputs[0], Decimal(vix), crwv_inputs[3], crwv_inputs[2].sma_200, today=as_of
    )
    nvda_veto = check_vetoes(
        nvda_inputs[2].rsi_14, nvda_inputs[0], Decimal(vix), nvda_inputs[3], nvda_inputs[2].sma_200, today=as_of
    )
    assert crwv_veto == nvda_veto
