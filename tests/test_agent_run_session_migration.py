from __future__ import annotations

from importlib import import_module
from pathlib import Path

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_agent_run_session_correlation_revision_chain():
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))

    script = ScriptDirectory.from_config(config)
    revision = script.get_revision("0016_agent_run_session")
    assert revision is not None
    assert revision.down_revision == "0015_agent_run_trace_id"


def test_agent_run_session_migration_upgrades_legacy_rows_and_downgrades(db_engine):
    migration = import_module("migrations.versions.0016_agent_run_session_correlation")
    with db_engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS agent_run_steps CASCADE"))
        connection.execute(text("DROP TABLE IF EXISTS agent_runs CASCADE"))
        connection.execute(
            text(
                "CREATE TABLE agent_runs ("
                "run_id VARCHAR(36) PRIMARY KEY, "
                "trace_id VARCHAR(32), "
                "ticker VARCHAR(16) NOT NULL, "
                "created_at TIMESTAMPTZ NOT NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO agent_runs (run_id, trace_id, ticker, created_at) "
                "VALUES ('legacy-run-1', '0123456789abcdef0123456789abcdef', 'NVDA', '2026-01-02T12:00:00+00:00')"
            )
        )

        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()

        legacy_row = connection.execute(
            text(
                "SELECT session_id, caller_channel, actor_ref "
                "FROM agent_runs WHERE run_id = 'legacy-run-1'"
            )
        ).one()
        assert tuple(legacy_row) == (None, None, None)

        columns = {col["name"]: col for col in inspect(connection).get_columns("agent_runs")}
        assert columns["session_id"]["nullable"] is True
        assert columns["caller_channel"]["nullable"] is True
        assert columns["actor_ref"]["nullable"] is True

        index_names = {index["name"] for index in inspect(connection).get_indexes("agent_runs")}
        assert {
            "ix_agent_runs_session_id",
            "ix_agent_runs_caller_channel",
            "ix_agent_runs_actor_ref",
        } <= index_names

        connection.execute(
            text(
                "INSERT INTO agent_runs "
                "(run_id, trace_id, session_id, caller_channel, actor_ref, ticker, created_at) "
                "VALUES ('correlated-run-1', 'fedcba9876543210fedcba9876543210', "
                "'sess-1', 'gemini_enterprise', 'actor_0123456789abcdef01234567', "
                "'AAPL', '2026-01-03T12:00:00+00:00')"
            )
        )
        correlated = connection.execute(
            text(
                "SELECT session_id, caller_channel, actor_ref "
                "FROM agent_runs WHERE run_id = 'correlated-run-1'"
            )
        ).one()
        assert tuple(correlated) == (
            "sess-1",
            "gemini_enterprise",
            "actor_0123456789abcdef01234567",
        )

        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()

        assert set(col["name"] for col in inspect(connection).get_columns("agent_runs")) == {
            "run_id",
            "trace_id",
            "ticker",
            "created_at",
        }
        remaining_indexes = {index["name"] for index in inspect(connection).get_indexes("agent_runs")}
        assert "ix_agent_runs_session_id" not in remaining_indexes
        assert "ix_agent_runs_caller_channel" not in remaining_indexes
        assert "ix_agent_runs_actor_ref" not in remaining_indexes
