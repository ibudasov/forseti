from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from testcontainers.community.postgres import PostgresContainer

from app.db.backtest_repository import (
    count_trade_backtest_snapshots,
    get_backtest_run,
    get_cached_backtest_run,
    list_trade_backtest_snapshots,
    save_backtest_run_idempotent,
    upsert_trade_backtest_snapshot,
)
from app.db.models import StrategyBacktestRun, TradeBacktestSnapshot
from app.jobs import housekeeping
from app.jobs.housekeeping import HousekeepingContext
from app.services.redaction import redact, sanitize_payload
from tests.conftest import PGVECTOR_IMAGE

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKTEST_HK_DB = "backtest_housekeeping_test"
BACKTEST_HK_ROLE = "forseti_app_backtest_hk_test"
BACKTEST_HK_PASSWORD = "backtest-app-password-for-tests"


def _make_run(
    *,
    run_id: str = "run-11111111-1111-1111-1111-111111111111",
    mode: str = "single_ticker",
    scope_key: str = "TICKER:NVDA",
    ticker: str | None = "NVDA",
    start_date: date = date(2025, 1, 2),
    as_of_date: date = date(2026, 1, 2),
    engine_version: str = "backtest-v1",
    strategy_config_hash: str = "a" * 64,
) -> StrategyBacktestRun:
    return StrategyBacktestRun(
        run_id=run_id,
        mode=mode,
        scope_key=scope_key,
        ticker=ticker,
        start_date=start_date,
        as_of_date=as_of_date,
        engine_version=engine_version,
        strategy_config_hash=strategy_config_hash,
        strategy_config={"account_size_eur": "10000.00", "risk_percentage": "0.01"},
        cost_model={"slippage_bps": "5.0", "spread_bps": "5.0"},
        survivorship_caveat="Active universe excludes delisted equities.",
        total_trades=4,
        win_rate=Decimal("0.750000"),
        gross_return_pct=Decimal("12.500000"),
        net_return_after_costs_pct=Decimal("12.100000"),
        total_costs_eur=Decimal("40.0000"),
        max_drawdown_eur=Decimal("320.5000"),
        max_drawdown_pct=Decimal("3.205000"),
        phase1_drawdown_cap_eur=Decimal("1000.0000"),
        exceeded_drawdown_cap=False,
        ending_equity_eur=Decimal("11210.0000"),
        metrics_summary={"closed_trades": 4, "total_trades": 4},
    )


def _make_snapshot(
    *,
    client_order_id: str = "forseti-nvda-20260102-0001",
    account_mode: str = "paper",
    ticker: str = "NVDA",
    symbol_backtest_run_id: str,
    portfolio_backtest_run_id: str,
    broker_order_id: str | None = "9b7f3e4a-1234-4567-8901-abcdef123456",
    trace_id: str | None = "0123456789abcdef0123456789abcdef",
    order_plan: dict[str, Any] | None = None,
) -> TradeBacktestSnapshot:
    return TradeBacktestSnapshot(
        client_order_id=client_order_id,
        account_mode=account_mode,
        ticker=ticker,
        broker_order_id=broker_order_id,
        trace_id=trace_id,
        agent_run_id="agent-run-1234",
        symbol_backtest_run_id=symbol_backtest_run_id,
        portfolio_backtest_run_id=portfolio_backtest_run_id,
        as_of_date=date(2026, 1, 2),
        engine_version="backtest-v1",
        strategy_config_hash="a" * 64,
        order_plan=order_plan or {"ticker": ticker, "qty": 5, "limit_price": 125.5},
        symbol_summary={"total_trades": 4, "net_return_after_costs_pct": 12.1},
        portfolio_summary={"total_trades": 12, "net_return_after_costs_pct": 9.4},
        survivorship_caveat="Active universe excludes delisted equities.",
        submitted_at=datetime(2026, 1, 2, 14, 30, tzinfo=timezone.utc),
    )


@contextmanager
def _disposable_housekeeping_db():
    configured_url = os.getenv("TEST_DATABASE_URL")
    if configured_url:
        server = make_url(configured_url)
        maintenance = create_engine(server.set(database="postgres"), isolation_level="AUTOCOMMIT")
        with maintenance.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{BACKTEST_HK_DB}" WITH (FORCE)'))
            connection.execute(text(f'CREATE DATABASE "{BACKTEST_HK_DB}"'))
        try:
            yield server.set(database=BACKTEST_HK_DB).render_as_string(hide_password=False)
        finally:
            with maintenance.connect() as connection:
                connection.execute(text(f'DROP DATABASE IF EXISTS "{BACKTEST_HK_DB}" WITH (FORCE)'))
                connection.execute(text(f'DROP ROLE IF EXISTS "{BACKTEST_HK_ROLE}"'))
            maintenance.dispose()
        return

    with PostgresContainer(PGVECTOR_IMAGE) as postgres:
        yield postgres.get_connection_url()


def test_alembic_0017_revision_chain():
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))

    script = ScriptDirectory.from_config(config)
    revision = script.get_revision("0017_backtest_persistence")
    assert revision is not None
    assert revision.down_revision == "0016_agent_run_session"


def test_alembic_0017_upgrade_and_downgrade(db_engine):
    migration = import_module("migrations.versions.0017_backtest_persistence")
    with db_engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS trade_backtest_snapshots CASCADE"))
        connection.execute(text("DROP TABLE IF EXISTS strategy_backtest_runs CASCADE"))

        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()

        inspector = inspect(connection)
        assert inspector.has_table("strategy_backtest_runs")
        assert inspector.has_table("trade_backtest_snapshots")

        run_columns = {col["name"] for col in inspector.get_columns("strategy_backtest_runs")}
        assert {
            "run_id",
            "mode",
            "scope_key",
            "ticker",
            "start_date",
            "as_of_date",
            "engine_version",
            "strategy_config_hash",
            "strategy_config",
            "cost_model",
            "survivorship_caveat",
            "total_trades",
            "win_rate",
            "gross_return_pct",
            "net_return_after_costs_pct",
            "total_costs_eur",
            "max_drawdown_eur",
            "max_drawdown_pct",
            "phase1_drawdown_cap_eur",
            "exceeded_drawdown_cap",
            "ending_equity_eur",
            "metrics_summary",
            "created_at",
        } <= run_columns

        snapshot_columns = {col["name"] for col in inspector.get_columns("trade_backtest_snapshots")}
        assert {
            "id",
            "client_order_id",
            "account_mode",
            "ticker",
            "broker_order_id",
            "trace_id",
            "agent_run_id",
            "symbol_backtest_run_id",
            "portfolio_backtest_run_id",
            "as_of_date",
            "engine_version",
            "strategy_config_hash",
            "order_plan",
            "symbol_summary",
            "portfolio_summary",
            "survivorship_caveat",
            "submitted_at",
            "created_at",
            "updated_at",
        } <= snapshot_columns

        run_uniques = {uc["name"] for uc in inspector.get_unique_constraints("strategy_backtest_runs")}
        assert "uq_strategy_backtest_runs_cache" in run_uniques
        snapshot_uniques = {uc["name"] for uc in inspector.get_unique_constraints("trade_backtest_snapshots")}
        assert "uq_trade_backtest_snapshots_client_order_id" in snapshot_uniques

        run_indexes = {ix["name"] for ix in inspector.get_indexes("strategy_backtest_runs")}
        assert {
            "ix_strategy_backtest_runs_ticker",
            "ix_strategy_backtest_runs_as_of_date",
            "ix_strategy_backtest_runs_strategy_config_hash",
        } <= run_indexes
        snapshot_indexes = {ix["name"] for ix in inspector.get_indexes("trade_backtest_snapshots")}
        assert {
            "ix_trade_backtest_snapshots_ticker",
            "ix_trade_backtest_snapshots_trace_id",
            "ix_trade_backtest_snapshots_symbol_backtest_run_id",
            "ix_trade_backtest_snapshots_portfolio_backtest_run_id",
            "ix_trade_backtest_snapshots_as_of_date",
        } <= snapshot_indexes

        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()

        post_inspector = inspect(connection)
        assert not post_inspector.has_table("trade_backtest_snapshots")
        assert not post_inspector.has_table("strategy_backtest_runs")


def test_housekeeping_grants_forseti_app_rw_on_backtest_tables():
    with _disposable_housekeeping_db() as owner_url:
        context = HousekeepingContext(
            database_url=owner_url,
            app_role=BACKTEST_HK_ROLE,
            app_password=BACKTEST_HK_PASSWORD,
            password_required=True,
        )
        housekeeping.run_housekeeping(context)

        owner_engine = create_engine(owner_url)
        app_url = make_url(owner_url).set(username=BACKTEST_HK_ROLE, password=BACKTEST_HK_PASSWORD)
        app_engine = create_engine(app_url)
        try:
            with owner_engine.connect() as connection:
                for table in ("strategy_backtest_runs", "trade_backtest_snapshots"):
                    for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
                        allowed = connection.execute(
                            text("SELECT has_table_privilege(:role, :table, :privilege)"),
                            {"role": BACKTEST_HK_ROLE, "table": f"public.{table}", "privilege": privilege},
                        ).scalar()
                        assert allowed is True

            symbol_run = save_backtest_run_idempotent(
                _make_run(run_id="hk-sym-run", scope_key="TICKER:NVDA", ticker="NVDA"),
                engine=app_engine,
            )
            portfolio_run = save_backtest_run_idempotent(
                _make_run(run_id="hk-port-run", mode="portfolio", scope_key="PORTFOLIO", ticker=None),
                engine=app_engine,
            )
            snapshot = upsert_trade_backtest_snapshot(
                _make_snapshot(
                    client_order_id="hk-client-order-1",
                    symbol_backtest_run_id=symbol_run.run_id,
                    portfolio_backtest_run_id=portfolio_run.run_id,
                ),
                engine=app_engine,
            )
            assert snapshot.id is not None

            with app_engine.begin() as connection:
                connection.execute(
                    text("UPDATE trade_backtest_snapshots SET ticker = 'MSFT' WHERE id = :id"),
                    {"id": snapshot.id},
                )
                row_ticker = connection.execute(
                    text("SELECT ticker FROM trade_backtest_snapshots WHERE id = :id"),
                    {"id": snapshot.id},
                ).scalar()
                assert row_ticker == "MSFT"
                connection.execute(
                    text("DELETE FROM trade_backtest_snapshots WHERE id = :id"),
                    {"id": snapshot.id},
                )
                connection.execute(text("DELETE FROM strategy_backtest_runs"))
        finally:
            app_engine.dispose()
            owner_engine.dispose()


def test_backtest_run_cache_conflict_idempotency_and_mode_check(db_engine):
    first = save_backtest_run_idempotent(
        _make_run(run_id="run-canonical-1", scope_key="TICKER:NVDA", ticker="nvda"),
        engine=db_engine,
    )
    duplicate = save_backtest_run_idempotent(
        _make_run(run_id="run-duplicate-2", scope_key="TICKER:NVDA", ticker="NVDA"),
        engine=db_engine,
    )

    assert first.run_id == "run-canonical-1"
    assert first.ticker == "NVDA"
    assert duplicate.run_id == "run-canonical-1"

    cached = get_cached_backtest_run(
        scope_key="TICKER:NVDA",
        start_date=date(2025, 1, 2),
        as_of_date=date(2026, 1, 2),
        engine_version="backtest-v1",
        strategy_config_hash="a" * 64,
        engine=db_engine,
    )
    assert cached is not None
    assert cached.run_id == "run-canonical-1"
    assert get_backtest_run("run-canonical-1", engine=db_engine) is not None
    assert get_backtest_run("run-duplicate-2", engine=db_engine) is None

    with pytest.raises(IntegrityError):
        save_backtest_run_idempotent(
            _make_run(run_id="run-bad-mode", mode="invalid_mode", scope_key="TICKER:AMD"),
            engine=db_engine,
        )


def test_trade_snapshot_idempotent_upsert_filters_and_account_mode_check(db_engine):
    symbol_run = save_backtest_run_idempotent(
        _make_run(run_id="sym-run-1", mode="single_ticker", scope_key="TICKER:NVDA", ticker="NVDA"),
        engine=db_engine,
    )
    portfolio_run = save_backtest_run_idempotent(
        _make_run(run_id="port-run-1", mode="portfolio", scope_key="PORTFOLIO", ticker=None),
        engine=db_engine,
    )

    created = upsert_trade_backtest_snapshot(
        _make_snapshot(
            client_order_id="client-order-replay-1",
            account_mode="paper",
            ticker="nvda",
            broker_order_id="broker-1",
            symbol_backtest_run_id=symbol_run.run_id,
            portfolio_backtest_run_id=portfolio_run.run_id,
            order_plan={"limit_price": 120.5, "api_key": "PK1234567890ABCDEF12"},
        ),
        engine=db_engine,
    )
    replayed = upsert_trade_backtest_snapshot(
        _make_snapshot(
            client_order_id="client-order-replay-1",
            account_mode="live",
            ticker="NVDA",
            broker_order_id="broker-2",
            symbol_backtest_run_id=symbol_run.run_id,
            portfolio_backtest_run_id=portfolio_run.run_id,
            order_plan={"limit_price": 122.25},
        ),
        engine=db_engine,
    )

    assert replayed.id == created.id
    assert replayed.created_at == created.created_at
    assert replayed.updated_at >= created.updated_at
    assert replayed.account_mode == "live"
    assert replayed.broker_order_id == "broker-2"
    assert replayed.order_plan == {"limit_price": 122.25}
    assert count_trade_backtest_snapshots(engine=db_engine) == 1

    second = upsert_trade_backtest_snapshot(
        _make_snapshot(
            client_order_id="client-order-2",
            account_mode="paper",
            ticker="MSFT",
            symbol_backtest_run_id=symbol_run.run_id,
            portfolio_backtest_run_id=portfolio_run.run_id,
        ),
        engine=db_engine,
    )
    assert second.id != created.id

    nvda_live = list_trade_backtest_snapshots(
        ticker="nvda",
        account_mode="live",
        engine=db_engine,
    )
    assert [item.client_order_id for item in nvda_live] == ["client-order-replay-1"]

    by_client = list_trade_backtest_snapshots(
        client_order_id="client-order-2",
        engine=db_engine,
    )
    assert [item.ticker for item in by_client] == ["MSFT"]
    assert len(list_trade_backtest_snapshots(limit=1, engine=db_engine)) == 1

    with pytest.raises(IntegrityError):
        upsert_trade_backtest_snapshot(
            _make_snapshot(
                client_order_id="client-order-invalid-mode",
                account_mode="margin",
                symbol_backtest_run_id=symbol_run.run_id,
                portfolio_backtest_run_id=portfolio_run.run_id,
            ),
            engine=db_engine,
        )


def test_redact_unchanged_and_sanitize_payload_scrubs_secrets_while_preserving_ids_and_decimals():
    assert redact("url https://example.com email u@example.com projects/123456789") == (
        "url [url] email [email] projects/[project-number]"
    )

    synthetic_jwt = ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "payload", "sig"])
    synthetic_jwt_note = ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "aaa", "bbb"])
    raw_payload = {
        "account_number": "PA3123456789",
        "API_KEY": "PK1234567890ABCDEF12",
        "api_secret": "super-secret-value",
        "apca_api_key_id": "PK9999999999ABCDEF12",
        "APCA-API-SECRET-KEY": "secret-val",
        "authorization": f"Bearer {synthetic_jwt}",
        "bearer_token": "raw-bearer-secret",
        "id_token": "raw-id-token",
        "password": "db-password",
        "database_url": "postgresql://user:pass@host:5432/db",
        "client_order_id": "forseti-nvda-202612160115-abcdef1234567890",
        "trace_id": "0123456789abcdef0123456789abcdef",
        "run_id": "550e8400-e29b-41d4-a716-446655440000",
        "agent_run_id": "550e8400-e29b-41d4-a716-446655440000",
        "symbol_backtest_run_id": "660e8400-e29b-41d4-a716-446655440000",
        "portfolio_backtest_run_id": "770e8400-e29b-41d4-a716-446655440000",
        "broker_order_id": "123456789012",
        "order_id": "987654321012",
        "strategy_config_hash": "0123456789abcdef" * 4,
        "float_metric": 12.34567890123,
        "decimal_metric": Decimal("0.123456789012"),
        "decimal_string": "0.123456789012",
        "opaque_secret_blob": "very_long_secret_identifier_1234567890abcdef",
        "notes": [
            "Call https://forseti-api-xyz.a.run.app/backtests as trader@example.com",
            f"Auth Bearer mySecretToken_123.45 and {synthetic_jwt_note}",
            "Project projects/987654321098 key AK1234567890ABCDEF12 acct 987654321",
        ],
    }

    sanitized = sanitize_payload(raw_payload)
    for forbidden in (
        "account_number",
        "API_KEY",
        "api_secret",
        "apca_api_key_id",
        "APCA-API-SECRET-KEY",
        "authorization",
        "bearer_token",
        "id_token",
        "password",
        "database_url",
    ):
        assert forbidden not in sanitized

    assert sanitized["client_order_id"] == "forseti-nvda-202612160115-abcdef1234567890"
    assert sanitized["trace_id"] == "0123456789abcdef0123456789abcdef"
    assert sanitized["run_id"] == "550e8400-e29b-41d4-a716-446655440000"
    assert sanitized["agent_run_id"] == "550e8400-e29b-41d4-a716-446655440000"
    assert sanitized["symbol_backtest_run_id"] == "660e8400-e29b-41d4-a716-446655440000"
    assert sanitized["portfolio_backtest_run_id"] == "770e8400-e29b-41d4-a716-446655440000"
    assert sanitized["broker_order_id"] == "123456789012"
    assert sanitized["order_id"] == "987654321012"
    assert sanitized["strategy_config_hash"] == "0123456789abcdef" * 4
    assert sanitized["float_metric"] == 12.34567890123
    assert sanitized["decimal_metric"] == Decimal("0.123456789012")
    assert sanitized["decimal_string"] == "0.123456789012"
    assert sanitized["opaque_secret_blob"] == "[id]"

    joined_notes = " ".join(sanitized["notes"])
    assert "run.app" not in joined_notes
    assert "trader@example.com" not in joined_notes
    assert "mySecretToken" not in joined_notes
    assert "eyJhbGci" not in joined_notes
    assert "987654321098" not in joined_notes
    assert "AK1234567890ABCDEF12" not in joined_notes
    assert "987654321" not in joined_notes
    assert "projects/[project-number]" in joined_notes


def test_upsert_trade_backtest_snapshot_sanitizes_json_payloads(db_engine):
    symbol_run = save_backtest_run_idempotent(
        _make_run(run_id="sym-san-1", mode="single_ticker", scope_key="TICKER:NVDA", ticker="NVDA"),
        engine=db_engine,
    )
    portfolio_run = save_backtest_run_idempotent(
        _make_run(run_id="port-san-1", mode="portfolio", scope_key="PORTFOLIO", ticker=None),
        engine=db_engine,
    )

    stored = upsert_trade_backtest_snapshot(
        _make_snapshot(
            client_order_id="client-san-1",
            symbol_backtest_run_id=symbol_run.run_id,
            portfolio_backtest_run_id=portfolio_run.run_id,
            order_plan={
                "account_number": "PA123456789",
                "client_order_id": "client-san-1",
                "endpoint": "https://forseti-api-private.a.run.app/backtests",
                "limit_price": 125.5,
            },
        ),
        engine=db_engine,
    )

    assert "account_number" not in stored.order_plan
    assert stored.order_plan["client_order_id"] == "client-san-1"
    assert stored.order_plan["endpoint"] == "[url]"
    assert stored.order_plan["limit_price"] == 125.5
