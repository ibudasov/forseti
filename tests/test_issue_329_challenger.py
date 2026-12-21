"""Gate 2 challenger regression probes for Issue #329 (narrower-scope sector diversification)."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import json
from pathlib import Path
import time
from typing import Any

from alembic import command
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DataError, IntegrityError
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
from app.db.repository import list_active_securities
from app.ingestion.universe import UNIVERSE, UniverseSecurity, seed_universe
from app.jobs import daily_refresh, housekeeping
from app.rag.ingestion.news import SectorNewsIngestor
from app.services import screening as screening_service
from app.services.screening import run_screening
from app.services.universe_diagnostics import build_universe_diagnostics
from scripts.paper_trading.models import (
    BracketOrderPlan,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    SubmittedOrder,
    TradeSignal,
)
from scripts.paper_trading.runner import execute_signals
from tests.test_housekeeping import _disposable_database

REPO_ROOT = Path(__file__).resolve().parent.parent
REV_0019 = "0019_sizing_fx_and_precision"
REV_0020 = "0020_add_diversified_sector_tags"

LEGACY_43_TICKERS: frozenset[str] = frozenset(
    entry.ticker for entry in UNIVERSE[:43]
)
NEW_25_SECTORS: tuple[tuple[str, str, str, str], ...] = (
    ("LLY", "Eli Lilly and Company", "NYSE", "healthcare"),
    ("JPM", "JPMorgan Chase & Co.", "NYSE", "financials"),
    ("CAT", "Caterpillar Inc.", "NYSE", "industrials"),
    ("XOM", "Exxon Mobil Corporation", "NYSE", "energy"),
    ("COST", "Costco Wholesale Corporation", "NASDAQ", "consumer_staples"),
)


def _insert_raw_security(engine, ticker: str, name: str, exchange: str, sector_tag: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO security (ticker, name, exchange, sector_tag) "
                "VALUES (:ticker, :name, :exchange, :sector_tag)"
            ),
            {
                "ticker": ticker,
                "name": name,
                "exchange": exchange,
                "sector_tag": sector_tag,
            },
        )


class _ChallengerBroker:
    def __init__(self, *, equity: str = "100000.00", positions: list[PaperPosition] | None = None) -> None:
        bal = Decimal(equity)
        self._account = PaperAccount(
            account_number="PA3CHALLENGER",
            status="ACTIVE",
            currency="USD",
            buying_power=bal,
            cash=bal,
            equity=bal,
            portfolio_value=bal,
            trading_blocked=False,
            account_blocked=False,
        )
        self._positions = positions or []

    def get_account(self) -> PaperAccount:
        return self._account

    def list_open_positions(self) -> list[PaperPosition]:
        return list(self._positions)

    def list_open_orders(self) -> list[PaperOrder]:
        return []

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        raise AssertionError("Dry-run challenger test must not submit orders")


class _StubUniverseClient:
    def __init__(self, universe_items: list[dict[str, str]]) -> None:
        self._items = universe_items

    def list_universe(self) -> dict[str, object]:
        return {"items": self._items, "universe_size": len(self._items)}

    def persist_trade_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {}


def test_challenger_migration_0020_per_sector_downgrade_block_and_constraint_enforcement() -> None:
    with _disposable_database("challenger_mig_0020_test") as database_url:
        config = housekeeping._alembic_config(database_url)
        engine = create_engine(database_url)
        try:
            command.upgrade(config, REV_0019)
            assert housekeeping._current_revision(database_url) == REV_0019

            _insert_raw_security(engine, "NVDA", "NVIDIA Corporation", "NASDAQ", "ai")
            _insert_raw_security(engine, "CRWV", "CoreWeave, Inc.", "NASDAQ", "neocloud")

            command.upgrade(config, REV_0020)
            assert housekeeping._current_revision(database_url) == REV_0020

            for ticker, name, exchange, sector in NEW_25_SECTORS:
                _insert_raw_security(engine, ticker, name, exchange, sector)

            for bad_idx, bad_tag in enumerate(("health_care", "unknown", "", "AI", "consumer")):
                with pytest.raises(IntegrityError):
                    _insert_raw_security(engine, f"BAD{bad_idx}", "Bad Corp", "NYSE", bad_tag)

            with pytest.raises(DataError):
                _insert_raw_security(engine, "TOOLONG", "Bad Corp", "NYSE", "x" * 33)

            # Removing 4 of 5 new-sector rows must STILL fail downgrade 0020 -> 0019 while 1 remains.
            for idx, (ticker, _, _, _) in enumerate(NEW_25_SECTORS):
                with pytest.raises(IntegrityError):
                    command.downgrade(config, REV_0019)
                with engine.begin() as connection:
                    connection.execute(text("DELETE FROM security WHERE ticker = :t"), {"t": ticker})
                if idx == len(NEW_25_SECTORS) - 1:
                    break

            command.downgrade(config, REV_0019)
            assert housekeeping._current_revision(database_url) == REV_0019

            with engine.connect() as connection:
                legacy_rows = connection.execute(
                    text("SELECT ticker, sector_tag FROM security ORDER BY ticker")
                ).all()
            assert legacy_rows == [("CRWV", "neocloud"), ("NVDA", "ai")]
        finally:
            engine.dispose()


def test_challenger_seed_universe_upgrade_from_43_preserves_inactive_and_updates_idempotently(
    db_engine,
) -> None:
    legacy_entries: tuple[UniverseSecurity, ...] = UNIVERSE[:43]
    assert {e.ticker for e in legacy_entries} == LEGACY_43_TICKERS

    with Session(db_engine) as session:
        session.add_all(
            [
                Security(
                    ticker=entry.ticker,
                    name="Stale Legacy Name" if entry.ticker == "NBIS" else entry.name,
                    exchange="NYSE" if entry.ticker == "NBIS" else entry.exchange,
                    sector_tag=entry.sector_tag,
                    currency="USD",
                    is_active=entry.ticker != "NBIS",
                )
                for entry in legacy_entries
            ]
        )
        session.commit()

    inserted_upgrade = seed_universe(engine=db_engine)
    assert inserted_upgrade == 25

    with Session(db_engine) as session:
        all_rows = session.exec(select(Security)).all()
        assert len(all_rows) == 68
        assert len({row.ticker for row in all_rows}) == 68

        nbis = session.exec(select(Security).where(Security.ticker == "NBIS")).one()
        assert nbis.is_active is False
        assert nbis.name == "Nebius Group N.V."
        assert nbis.exchange == "NASDAQ"

        lly = session.exec(select(Security).where(Security.ticker == "LLY")).one()
        assert lly.is_active is True
        lly.is_active = False
        lly.name = "Old Lilly Name"
        lly.exchange = "NASDAQ"
        session.add(lly)
        session.commit()

    inserted_repeat = seed_universe(engine=db_engine)
    assert inserted_repeat == 0

    with Session(db_engine) as session:
        final_rows = session.exec(select(Security)).all()
        assert len(final_rows) == 68
        assert len({row.ticker for row in final_rows}) == 68

        refreshed_nbis = session.exec(select(Security).where(Security.ticker == "NBIS")).one()
        refreshed_lly = session.exec(select(Security).where(Security.ticker == "LLY")).one()
        assert refreshed_nbis.is_active is False
        assert refreshed_lly.is_active is False
        assert refreshed_lly.name == "Eli Lilly and Company"
        assert refreshed_lly.exchange == "NYSE"

    active = list_active_securities(engine=db_engine)
    assert len(active) == 66
    assert {"NBIS", "LLY"}.isdisjoint({sec.ticker for sec in active})


def _seed_68_synthetic_universe(db_engine, as_of: date) -> dict[str, str]:
    seed_universe(engine=db_engine)
    start_date = as_of - timedelta(days=204)
    with Session(db_engine) as session:
        securities = session.exec(select(Security)).all()
        assert len(securities) == 68
        sector_by_ticker = {
            sec.ticker: (
                sec.sector_tag.value if hasattr(sec.sector_tag, "value") else str(sec.sector_tag)
            )
            for sec in securities
        }
        session.add(MacroDaily(obs_date=as_of, vix=Decimal("18.00"), eur_usd=Decimal("1.1000")))

        for sec in securities:
            assert sec.id is not None
            bars = [
                PriceBar(
                    security_id=sec.id,
                    bar_date=start_date + timedelta(days=idx),
                    open=Decimal("99.80") + Decimal("0.20") * Decimal(idx),
                    high=Decimal("100.80") + Decimal("0.20") * Decimal(idx),
                    low=Decimal("99.20") + Decimal("0.20") * Decimal(idx),
                    close=Decimal("100.00") + Decimal("0.20") * Decimal(idx),
                    volume=2_000_000,
                )
                for idx in range(205)
            ]
            session.add_all(bars)
            session.add(
                TechnicalFeature(
                    security_id=sec.id,
                    as_of_date=as_of,
                    rsi_14=Decimal("55.00"),
                    sma_50=Decimal("135.00"),
                    sma_200=Decimal("120.00"),
                    volume_trend=Decimal("1.25"),
                )
            )
            session.add(
                Fundamental(
                    security_id=sec.id,
                    as_of_date=as_of - timedelta(days=10),
                    revenue_growth=Decimal("0.30"),
                    fcf=Decimal("5000000000"),
                    debt_to_equity=Decimal("0.30"),
                    eps_trend=Decimal("0.20"),
                    margins=Decimal("0.28"),
                    raw_payload={},
                )
            )
            session.add(
                EarningsEvent(
                    security_id=sec.id,
                    report_date=as_of + timedelta(days=30),
                    confirmed=True,
                )
            )
        session.commit()
    return sector_by_ticker


def test_challenger_screening_68_runtime_diagnostics_and_portfolio_sector_caps(db_engine) -> None:
    as_of = date(2026, 9, 8)
    sector_by_ticker = _seed_68_synthetic_universe(db_engine, as_of)

    started = time.perf_counter()
    screening = run_screening(engine=db_engine, today=as_of, verbose=True)
    elapsed_seconds = time.perf_counter() - started

    assert elapsed_seconds < 3.0, f"run_screening on 68 tickers took {elapsed_seconds:.3f}s (>= 3.0s)"
    assert screening.universe_size == 68
    assert screening.analyzed_count == 68
    assert screening.failed_count == 0
    assert screening.trade_count == 68
    assert {item.sector_tag for item in screening.items} == {tag.value for tag in SectorTag}

    diagnostics = build_universe_diagnostics(engine=db_engine, today=as_of)
    assert diagnostics.universe_size == 68
    assert diagnostics.coverage.tickers_with_200_bars == 68

    # Convert screening items into TradeSignals without explicit sector_tag to also probe
    # _SectorResolver fallback via list_universe() across all 13 sectors.
    signals = [
        TradeSignal(
            ticker=item.ticker,
            decision="trade",
            sector_tag=None,
            entry_range=(Decimal("140.00"), Decimal("141.00")),
            stop_loss=Decimal("134.00"),
            take_profit=(Decimal("155.00"), Decimal("162.00")),
            risk_reward=Decimal("2.0"),
            position_size_eur=Decimal("5000.00"),
            shares=35,
            fx_usd_per_eur=Decimal("1.10"),
            confidence=Decimal(f"{item.confidence:.4f}"),
            trace_id=f"trace-{item.ticker.lower()}",
        )
        for item in screening.items
    ]
    universe_stub = _StubUniverseClient(
        [{"ticker": ticker, "sector_tag": sector} for ticker, sector in sector_by_ticker.items()]
    )
    risk_config = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.10"),
        max_positions_per_sector=2,
        max_open_positions=6,
        slot_ranking="confidence_desc",
        drawdown_throttle_pct=None,
    )
    report = execute_signals(
        signals,
        broker=_ChallengerBroker(equity="100000.00"),
        execute=False,
        forseti=universe_stub,
        risk_config=risk_config,
    )
    admitted = [res for res in report.results if res.outcome == "dry_run"]
    assert len(admitted) == 6
    assert report.portfolio_risk_after is not None
    assert "unknown" not in report.portfolio_risk_after.by_sector
    assert all(summary.active_slots <= 2 for summary in report.portfolio_risk_after.by_sector.values())

    # Probe existing-position sector collision: 2 healthcare + 1 financials open positions.
    existing_positions = [
        PaperPosition(
            symbol="LLY",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("140.00"),
            current_price=Decimal("142.00"),
            market_value=Decimal("1420.00"),
            unrealized_pl=Decimal("20.00"),
        ),
        PaperPosition(
            symbol="UNH",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("140.00"),
            current_price=Decimal("142.00"),
            market_value=Decimal("1420.00"),
            unrealized_pl=Decimal("20.00"),
        ),
        PaperPosition(
            symbol="JPM",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("140.00"),
            current_price=Decimal("142.00"),
            market_value=Decimal("1420.00"),
            unrealized_pl=Decimal("20.00"),
        ),
    ]
    diversified_subset = [
        sig for sig in signals if sig.ticker in {"ABBV", "V", "CAT", "XOM", "COST"}
    ]
    collision_report = execute_signals(
        diversified_subset,
        broker=_ChallengerBroker(equity="100000.00", positions=existing_positions),
        execute=False,
        forseti=universe_stub,
        risk_config=risk_config,
    )
    by_ticker_res = {res.ticker: res for res in collision_report.results}
    assert by_ticker_res["ABBV"].outcome == "skipped"
    assert by_ticker_res["ABBV"].reason == "sector_cap_reached"
    admitted_new = {t for t, res in by_ticker_res.items() if res.outcome == "dry_run"}
    assert len(admitted_new) == 3
    assert admitted_new <= {"V", "CAT", "XOM", "COST"}
    skipped_cap = {t for t, res in by_ticker_res.items() if res.reason == "max_open_positions_reached"}
    assert skipped_cap == ({"V", "CAT", "XOM", "COST"} - admitted_new)
    assert collision_report.portfolio_risk_after is not None
    assert collision_report.portfolio_risk_after.active_slots_count == 6
    assert "unknown" not in collision_report.portfolio_risk_after.by_sector


def test_challenger_no_311_scope_bleed_and_openapi_trust_proxy_parity() -> None:
    expected_tags = {tag.value for tag in SectorTag}
    assert len(expected_tags) == 13
    assert len(UNIVERSE) == 68

    openapi_spec = json.loads((REPO_ROOT / "conversational_agent" / "openapi.json").read_text(encoding="utf-8"))
    openapi_sectors = openapi_spec["components"]["schemas"]["SectorTag"]["enum"]
    assert len(openapi_sectors) == 13
    assert set(openapi_sectors) == expected_tags

    trust_payload = json.loads((REPO_ROOT / "scripts" / "trust_tickers.json").read_text(encoding="utf-8"))
    trust_entries = trust_payload["tickers"]
    assert len(trust_entries) == 13
    assert {item["sector"] for item in trust_entries} == expected_tags
    universe_by_ticker = {entry.ticker: entry.sector_tag.value for entry in UNIVERSE}
    for item in trust_entries:
        assert universe_by_ticker[item["ticker"]] == item["sector"]

    assert set(SectorNewsIngestor.SECTOR_PROXY_TICKERS.keys()) == expected_tags
    for sector, proxy in SectorNewsIngestor.SECTOR_PROXY_TICKERS.items():
        assert universe_by_ticker[proxy] == sector

    # Verify no #311 two-tier funnel or ADV liquidity screening bleed in daily_refresh or screening.
    for module in (daily_refresh, screening_service):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        for forbidden in ("tier_1", "tier_2", "two_tier", "adv_threshold", "average_dollar_volume"):
            assert forbidden not in source, f"Unexpected #311 symbol {forbidden!r} in {module.__name__}"
