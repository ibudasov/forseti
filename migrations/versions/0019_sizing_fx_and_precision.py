"""add macro_daily.eur_usd and widen recommendation.position_size.

Revision ID: 0019_sizing_fx_and_precision
Revises: 0018_add_neocloud_sector_tag
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0019_sizing_fx_and_precision"
down_revision = "0018_add_neocloud_sector_tag"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("macro_daily", sa.Column("eur_usd", sa.Numeric(10, 6), nullable=True))
    op.alter_column(
        "recommendation",
        "position_size",
        existing_type=sa.Numeric(10, 4),
        type_=sa.Numeric(14, 4),
        existing_nullable=True,
    )


def downgrade() -> None:
    op.alter_column(
        "recommendation",
        "position_size",
        existing_type=sa.Numeric(14, 4),
        type_=sa.Numeric(10, 4),
        existing_nullable=True,
    )
    op.drop_column("macro_daily", "eur_usd")
