"""add critic verdict, penalty, and haircut multiplier to trade_backtest_snapshots.

Revision ID: 0021_snapshot_critic_fields
Revises: 0020_add_diversified_sector_tags
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0021_snapshot_critic_fields"
down_revision = "0020_add_diversified_sector_tags"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "trade_backtest_snapshots",
        sa.Column("critic_verdict", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "trade_backtest_snapshots",
        sa.Column("critic_penalty", sa.Numeric(6, 4), nullable=True),
    )
    op.add_column(
        "trade_backtest_snapshots",
        sa.Column("critic_haircut_multiplier", sa.Numeric(6, 4), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("trade_backtest_snapshots", "critic_haircut_multiplier")
    op.drop_column("trade_backtest_snapshots", "critic_penalty")
    op.drop_column("trade_backtest_snapshots", "critic_verdict")
