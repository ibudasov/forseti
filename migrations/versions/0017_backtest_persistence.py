"""add strategy backtest runs and trade backtest snapshots tables.

Revision ID: 0017_backtest_persistence
Revises: 0016_agent_run_session
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0017_backtest_persistence"
down_revision = "0016_agent_run_session"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "strategy_backtest_runs",
        sa.Column("run_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("mode", sa.String(length=16), nullable=False),
        sa.Column("scope_key", sa.String(length=64), nullable=False),
        sa.Column("ticker", sa.String(length=16), nullable=True),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("as_of_date", sa.Date(), nullable=False),
        sa.Column("engine_version", sa.String(length=64), nullable=False),
        sa.Column("strategy_config_hash", sa.String(length=64), nullable=False),
        sa.Column("strategy_config", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("cost_model", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("survivorship_caveat", sa.Text(), nullable=False),
        sa.Column("total_trades", sa.Integer(), nullable=False),
        sa.Column("win_rate", sa.Numeric(8, 6), nullable=True),
        sa.Column("gross_return_pct", sa.Numeric(12, 6), nullable=False),
        sa.Column("net_return_after_costs_pct", sa.Numeric(12, 6), nullable=False),
        sa.Column("total_costs_eur", sa.Numeric(14, 4), nullable=False),
        sa.Column("max_drawdown_eur", sa.Numeric(14, 4), nullable=False),
        sa.Column("max_drawdown_pct", sa.Numeric(10, 6), nullable=False),
        sa.Column("phase1_drawdown_cap_eur", sa.Numeric(14, 4), nullable=False),
        sa.Column("exceeded_drawdown_cap", sa.Boolean(), nullable=False),
        sa.Column("ending_equity_eur", sa.Numeric(14, 4), nullable=False),
        sa.Column("metrics_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("timezone('utc', now())"),
        ),
        sa.CheckConstraint(
            "mode IN ('single_ticker', 'portfolio')",
            name="ck_strategy_backtest_runs_mode",
        ),
        sa.UniqueConstraint(
            "scope_key",
            "start_date",
            "as_of_date",
            "engine_version",
            "strategy_config_hash",
            name="uq_strategy_backtest_runs_cache",
        ),
    )
    op.create_index("ix_strategy_backtest_runs_ticker", "strategy_backtest_runs", ["ticker"])
    op.create_index("ix_strategy_backtest_runs_as_of_date", "strategy_backtest_runs", ["as_of_date"])
    op.create_index(
        "ix_strategy_backtest_runs_strategy_config_hash",
        "strategy_backtest_runs",
        ["strategy_config_hash"],
    )

    op.create_table(
        "trade_backtest_snapshots",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("client_order_id", sa.String(length=128), nullable=False),
        sa.Column("account_mode", sa.String(length=16), nullable=False),
        sa.Column("ticker", sa.String(length=16), nullable=False),
        sa.Column("broker_order_id", sa.String(length=128), nullable=True),
        sa.Column("trace_id", sa.String(length=64), nullable=True),
        sa.Column("agent_run_id", sa.String(length=36), nullable=True),
        sa.Column(
            "symbol_backtest_run_id",
            sa.String(length=36),
            sa.ForeignKey("strategy_backtest_runs.run_id"),
            nullable=False,
        ),
        sa.Column(
            "portfolio_backtest_run_id",
            sa.String(length=36),
            sa.ForeignKey("strategy_backtest_runs.run_id"),
            nullable=False,
        ),
        sa.Column("as_of_date", sa.Date(), nullable=False),
        sa.Column("engine_version", sa.String(length=64), nullable=False),
        sa.Column("strategy_config_hash", sa.String(length=64), nullable=False),
        sa.Column("order_plan", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("symbol_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("portfolio_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("survivorship_caveat", sa.Text(), nullable=False),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("timezone('utc', now())"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("timezone('utc', now())"),
        ),
        sa.CheckConstraint(
            "account_mode IN ('paper', 'live')",
            name="ck_trade_backtest_snapshots_account_mode",
        ),
        sa.UniqueConstraint(
            "client_order_id",
            name="uq_trade_backtest_snapshots_client_order_id",
        ),
    )
    op.create_index("ix_trade_backtest_snapshots_ticker", "trade_backtest_snapshots", ["ticker"])
    op.create_index("ix_trade_backtest_snapshots_trace_id", "trade_backtest_snapshots", ["trace_id"])
    op.create_index(
        "ix_trade_backtest_snapshots_symbol_backtest_run_id",
        "trade_backtest_snapshots",
        ["symbol_backtest_run_id"],
    )
    op.create_index(
        "ix_trade_backtest_snapshots_portfolio_backtest_run_id",
        "trade_backtest_snapshots",
        ["portfolio_backtest_run_id"],
    )
    op.create_index(
        "ix_trade_backtest_snapshots_as_of_date",
        "trade_backtest_snapshots",
        ["as_of_date"],
    )


def downgrade() -> None:
    op.drop_index("ix_trade_backtest_snapshots_as_of_date", table_name="trade_backtest_snapshots")
    op.drop_index(
        "ix_trade_backtest_snapshots_portfolio_backtest_run_id",
        table_name="trade_backtest_snapshots",
    )
    op.drop_index(
        "ix_trade_backtest_snapshots_symbol_backtest_run_id",
        table_name="trade_backtest_snapshots",
    )
    op.drop_index("ix_trade_backtest_snapshots_trace_id", table_name="trade_backtest_snapshots")
    op.drop_index("ix_trade_backtest_snapshots_ticker", table_name="trade_backtest_snapshots")
    op.drop_table("trade_backtest_snapshots")

    op.drop_index(
        "ix_strategy_backtest_runs_strategy_config_hash",
        table_name="strategy_backtest_runs",
    )
    op.drop_index("ix_strategy_backtest_runs_as_of_date", table_name="strategy_backtest_runs")
    op.drop_index("ix_strategy_backtest_runs_ticker", table_name="strategy_backtest_runs")
    op.drop_table("strategy_backtest_runs")
