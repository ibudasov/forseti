from __future__ import annotations

from datetime import date

import pandas as pd
from sqlmodel import Session, select

from app.db.models import SectorTag, Security
from app.ingestion import universe
from app.ingestion import vix as vix_module

EXPECTED_EXISTING_SECTOR_TAGS: dict[str, SectorTag] = {
    "NVDA": SectorTag.ai,
    "MSFT": SectorTag.ai,
    "GOOGL": SectorTag.ai,
    "AMD": SectorTag.ai,
    "PLTR": SectorTag.ai,
    "LMT": SectorTag.defence,
    "RTX": SectorTag.defence,
    "NOC": SectorTag.defence,
    "GD": SectorTag.defence,
    "KTOS": SectorTag.defence,
    "CEG": SectorTag.nuclear,
    "VST": SectorTag.nuclear,
    "SMR": SectorTag.nuclear,
    "OKLO": SectorTag.nuclear,
    "BWXT": SectorTag.nuclear,
    "NEE": SectorTag.green_energy,
    "ENPH": SectorTag.green_energy,
    "FSLR": SectorTag.green_energy,
    "BE": SectorTag.green_energy,
    "PLUG": SectorTag.green_energy,
    "IBM": SectorTag.quantum,
    "IONQ": SectorTag.quantum,
    "RGTI": SectorTag.quantum,
    "QBTS": SectorTag.quantum,
    "QUBT": SectorTag.quantum,
    "ISRG": SectorTag.robotics,
    "TER": SectorTag.robotics,
    "ZBRA": SectorTag.robotics,
    "SYM": SectorTag.robotics,
    "SERV": SectorTag.robotics,
    "RKLB": SectorTag.space,
    "LUNR": SectorTag.space,
    "ASTS": SectorTag.space,
    "SPCE": SectorTag.space,
    "PL": SectorTag.space,
}

EXPECTED_NEOCLOUD_TICKERS: set[str] = {
    "CRWV",
    "NBIS",
    "WYFI",
    "IREN",
    "APLD",
    "CORZ",
    "WULF",
    "CIFR",
}

EXPECTED_DIVERSIFIED_SECTOR_TICKERS: dict[SectorTag, set[str]] = {
    SectorTag.healthcare: {"LLY", "UNH", "ABBV", "TMO", "VRTX"},
    SectorTag.financials: {"JPM", "V", "GS", "BLK", "PGR"},
    SectorTag.industrials: {"CAT", "HON", "DE", "UNP", "URI"},
    SectorTag.energy: {"XOM", "CVX", "COP", "EOG", "MPC"},
    SectorTag.consumer_staples: {"COST", "PG", "KO", "PEP", "CL"},
}


def test_seed_universe_updates_existing_security_and_inserts_missing_ones(db_engine):
    with Session(db_engine) as session:
        session.add(
            Security(
                ticker="NVDA",
                name="Old Name",
                exchange="NYSE",
                sector_tag=SectorTag.ai,
                currency="USD",
                is_active=True,
            )
        )
        session.commit()

    inserted_count = universe.seed_universe(db_engine)

    assert inserted_count == len(universe.UNIVERSE) - 1
    with Session(db_engine) as session:
        updated = session.exec(select(Security).where(Security.ticker == "NVDA")).one()
        assert updated.name == "NVIDIA Corporation"
        assert updated.exchange == "NASDAQ"
        assert updated.sector_tag == SectorTag.ai


def test_seed_universe_is_noop_when_database_already_matches_the_universe(db_engine):
    with Session(db_engine) as session:
        session.add_all(
            [
                Security(
                    ticker=entry.ticker,
                    name=entry.name,
                    exchange=entry.exchange,
                    sector_tag=entry.sector_tag,
                    currency="USD",
                    is_active=True,
                )
                for entry in universe.UNIVERSE
            ]
        )
        session.commit()

    inserted_count = universe.seed_universe(db_engine)

    assert inserted_count == 0


def test_to_macro_rows_flattens_multiindex_columns_and_drops_missing_close_values():
    frame = pd.DataFrame(
        [
            [1.0, 2.0, None],
            [3.0, 4.0, 5.0],
        ],
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        columns=pd.MultiIndex.from_tuples(
            [
                ("VIX", "Open"),
                ("VIX", "Close"),
                ("VIX", "Volume"),
            ]
        ),
    )

    rows = vix_module.to_macro_rows(frame)

    assert len(rows) == 2
    assert rows[0].obs_date == date(2024, 1, 1)
    assert rows[0].vix == vix_module.Decimal("2.000")
    assert rows[1].obs_date == date(2024, 1, 2)
    assert rows[1].vix == vix_module.Decimal("4.000")


def test_ingest_vix_fetches_history_maps_rows_and_upserts_them(monkeypatch, db_engine):
    frame = pd.DataFrame(
        {"Close": [10.5, None]},
        index=pd.to_datetime(["2024-02-01", "2024-02-02"]),
    )

    monkeypatch.setattr(vix_module, "fetch_vix_history", lambda: frame)
    captured = {}

    def fake_upsert(rows, engine=None):
        captured["rows"] = rows

    monkeypatch.setattr(vix_module, "upsert_macro_daily_rows", fake_upsert)

    row_count = vix_module.ingest_vix(engine=db_engine)

    assert row_count == 1
    assert len(captured["rows"]) == 1
    assert captured["rows"][0].obs_date == date(2024, 2, 1)
    assert captured["rows"][0].vix == vix_module.Decimal("10.500")


def test_universe_contains_68_tickers_across_13_sectors_with_unchanged_existing_entries():
    assert len(universe.UNIVERSE) == 68
    by_ticker = {entry.ticker: entry for entry in universe.UNIVERSE}
    assert len(by_ticker) == 68

    for ticker, expected_sector in EXPECTED_EXISTING_SECTOR_TAGS.items():
        assert by_ticker[ticker].sector_tag == expected_sector

    neocloud_entries = [entry for entry in universe.UNIVERSE if entry.sector_tag == SectorTag.neocloud]
    assert {entry.ticker for entry in neocloud_entries} == EXPECTED_NEOCLOUD_TICKERS
    assert all(entry.exchange == "NASDAQ" for entry in neocloud_entries)

    for sector, expected_tickers in EXPECTED_DIVERSIFIED_SECTOR_TICKERS.items():
        sector_entries = [entry for entry in universe.UNIVERSE if entry.sector_tag == sector]
        assert {entry.ticker for entry in sector_entries} == expected_tickers
        assert all(entry.exchange in {"NASDAQ", "NYSE"} for entry in sector_entries)


def test_seed_universe_is_idempotent_and_preserves_inactive_neocloud_security(db_engine):
    first_inserted = universe.seed_universe(db_engine)
    second_inserted = universe.seed_universe(db_engine)

    assert first_inserted == 68
    assert second_inserted == 0

    with Session(db_engine) as session:
        seeded = session.exec(select(Security)).all()
        assert len(seeded) == 68
        assert all(row.currency == "USD" for row in seeded)

        neocloud_rows = {row.ticker: row for row in seeded if row.sector_tag == SectorTag.neocloud}
        assert set(neocloud_rows) == EXPECTED_NEOCLOUD_TICKERS
        assert all(row.exchange == "NASDAQ" for row in neocloud_rows.values())

        nbis = neocloud_rows["NBIS"]
        nbis.is_active = False
        nbis.name = "Old Nebius Name"
        session.add(nbis)
        session.commit()

    third_inserted = universe.seed_universe(db_engine)
    assert third_inserted == 0

    with Session(db_engine) as session:
        refreshed_nbis = session.exec(select(Security).where(Security.ticker == "NBIS")).one()
        assert refreshed_nbis.is_active is False
        assert refreshed_nbis.name == "Nebius Group N.V."
