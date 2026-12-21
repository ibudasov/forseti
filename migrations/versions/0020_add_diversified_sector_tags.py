"""add diversified non-thematic sector tags to security check constraint.

Revision ID: 0020_add_diversified_sector_tags
Revises: 0019_sizing_fx_and_precision
"""
from __future__ import annotations

from alembic import op

revision = "0020_add_diversified_sector_tags"
down_revision = "0019_sizing_fx_and_precision"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_security_sector_tag", "security", type_="check")
    op.create_check_constraint(
        "ck_security_sector_tag",
        "security",
        "sector_tag IN ("
        "'ai','defence','nuclear','green_energy','quantum','robotics','space','neocloud',"
        "'healthcare','financials','industrials','energy','consumer_staples'"
        ")",
    )


def downgrade() -> None:
    op.drop_constraint("ck_security_sector_tag", "security", type_="check")
    op.create_check_constraint(
        "ck_security_sector_tag",
        "security",
        "sector_tag IN ('ai','defence','nuclear','green_energy','quantum','robotics','space','neocloud')",
    )
