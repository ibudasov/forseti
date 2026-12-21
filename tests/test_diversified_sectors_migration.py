from __future__ import annotations

from alembic import command
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from app.jobs import housekeeping
from tests.test_housekeeping import _disposable_database

MIGRATION_TEST_DB = "diversified_sectors_migration_test"
REV_0019 = "0019_sizing_fx_and_precision"
REV_0020 = "0020_add_diversified_sector_tags"
NEW_SECTOR_SAMPLES: tuple[tuple[str, str, str, str], ...] = (
    ("LLY", "Eli Lilly and Company", "NYSE", "healthcare"),
    ("JPM", "JPMorgan Chase & Co.", "NYSE", "financials"),
    ("CAT", "Caterpillar Inc.", "NYSE", "industrials"),
    ("XOM", "Exxon Mobil Corporation", "NYSE", "energy"),
    ("COST", "Costco Wholesale Corporation", "NASDAQ", "consumer_staples"),
)


def _insert_security(engine, ticker: str, name: str, exchange: str, sector_tag: str) -> None:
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


def _assert_sector_rejected(engine, ticker: str, sector_tag: str) -> None:
    with pytest.raises(IntegrityError):
        _insert_security(engine, ticker, f"{ticker} Corp", "NYSE", sector_tag)


def test_alembic_single_head_and_diversified_sectors_revision_chain() -> None:
    config = housekeeping._alembic_config("postgresql://unused/db")
    script = ScriptDirectory.from_config(config)

    heads = script.get_heads()
    assert len(heads) == 1
    assert script.get_current_head() == heads[0]

    revision = script.get_revision(REV_0020)
    assert revision is not None
    assert revision.down_revision == REV_0019

    chain = [rev.revision for rev in script.walk_revisions(base="base", head=heads[0])]
    assert REV_0020 in chain


def test_diversified_sectors_migration_upgrade_downgrade_and_constraint_enforcement() -> None:
    with _disposable_database(MIGRATION_TEST_DB) as database_url:
        config = housekeeping._alembic_config(database_url)
        engine = create_engine(database_url)
        try:
            command.upgrade(config, REV_0019)
            assert housekeeping._current_revision(database_url) == REV_0019
            for ticker, _, _, sector in NEW_SECTOR_SAMPLES:
                _assert_sector_rejected(engine, ticker, sector)
            _insert_security(engine, "NVDA", "NVIDIA Corporation", "NASDAQ", "ai")
            _insert_security(engine, "CRWV", "CoreWeave, Inc.", "NASDAQ", "neocloud")

            command.upgrade(config, REV_0020)
            assert housekeeping._current_revision(database_url) == REV_0020
            for ticker, name, exchange, sector in NEW_SECTOR_SAMPLES:
                _insert_security(engine, ticker, name, exchange, sector)
            _assert_sector_rejected(engine, "BAD1", "invalid_sector")
            _assert_sector_rejected(engine, "BAD2", "health_care")

            with pytest.raises(IntegrityError):
                command.downgrade(config, REV_0019)

            with engine.begin() as connection:
                stored = connection.execute(
                    text("SELECT ticker, sector_tag FROM security WHERE ticker IN ('LLY','JPM','CAT','XOM','COST')")
                ).all()
                assert dict(stored) == {ticker: sector for ticker, _, _, sector in NEW_SECTOR_SAMPLES}
                connection.execute(
                    text("DELETE FROM security WHERE ticker IN ('LLY','JPM','CAT','XOM','COST')")
                )

            command.downgrade(config, REV_0019)
            assert housekeeping._current_revision(database_url) == REV_0019
            for ticker, _, _, sector in NEW_SECTOR_SAMPLES:
                _assert_sector_rejected(engine, ticker, sector)

            command.upgrade(config, REV_0020)
            assert housekeeping._current_revision(database_url) == REV_0020
            for ticker, name, exchange, sector in NEW_SECTOR_SAMPLES:
                _insert_security(engine, ticker, name, exchange, sector)
        finally:
            engine.dispose()
