"""add neocloud to security sector_tag check constraint.

Revision ID: 0018_add_neocloud_sector_tag
Revises: 0017_backtest_persistence
"""
from __future__ import annotations

from alembic import op

revision = "0018_add_neocloud_sector_tag"
down_revision = "0017_backtest_persistence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_security_sector_tag", "security", type_="check")
    op.create_check_constraint(
        "ck_security_sector_tag",
        "security",
        "sector_tag IN ('ai','defence','nuclear','green_energy','quantum','robotics','space','neocloud')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_security_sector_tag", "security", type_="check")
    op.create_check_constraint(
        "ck_security_sector_tag",
        "security",
        "sector_tag IN ('ai','defence','nuclear','green_energy','quantum','robotics','space')",
    )
