from __future__ import annotations

from alembic import command
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from app.jobs import housekeeping
from tests.test_housekeeping import _disposable_database

MIGRATION_TEST_DB = "neocloud_migration_test"
REV_0017 = "0017_backtest_persistence"
REV_0018 = "0018_add_neocloud_sector_tag"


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
        _insert_security(engine, ticker, f"{ticker} Corp", "NASDAQ", sector_tag)


def test_alembic_single_head_and_neocloud_revision_chain() -> None:
    config = housekeeping._alembic_config("postgresql://unused/db")
    script = ScriptDirectory.from_config(config)

    assert script.get_heads() == [REV_0018]
    assert script.get_current_head() == REV_0018

    revision = script.get_revision(REV_0018)
    assert revision is not None
    assert revision.down_revision == REV_0017


def test_neocloud_migration_upgrade_downgrade_and_constraint_enforcement() -> None:
    with _disposable_database(MIGRATION_TEST_DB) as database_url:
        config = housekeeping._alembic_config(database_url)
        engine = create_engine(database_url)
        try:
            command.upgrade(config, REV_0017)
            assert housekeeping._current_revision(database_url) == REV_0017
            _assert_sector_rejected(engine, "CRWV", "neocloud")
            _insert_security(engine, "NVDA", "NVIDIA Corporation", "NASDAQ", "ai")

            command.upgrade(config, "head")
            assert housekeeping._current_revision(database_url) == REV_0018
            _insert_security(engine, "CRWV", "CoreWeave, Inc.", "NASDAQ", "neocloud")
            _assert_sector_rejected(engine, "BAD1", "invalid_sector")
            _assert_sector_rejected(engine, "BAD2", "neoclouds")

            with pytest.raises(IntegrityError):
                command.downgrade(config, REV_0017)

            with engine.begin() as connection:
                stored_sector = connection.execute(
                    text("SELECT sector_tag FROM security WHERE ticker = 'CRWV'")
                ).scalar_one()
                assert stored_sector == "neocloud"
                connection.execute(text("DELETE FROM security WHERE ticker = 'CRWV'"))

            command.downgrade(config, REV_0017)
            assert housekeeping._current_revision(database_url) == REV_0017
            _assert_sector_rejected(engine, "CRWV", "neocloud")

            command.upgrade(config, "head")
            assert housekeeping._current_revision(database_url) == REV_0018
            _insert_security(engine, "CRWV", "CoreWeave, Inc.", "NASDAQ", "neocloud")
        finally:
            engine.dispose()
