"""add session correlation columns to agent runs.

Revision ID: 0016_agent_run_session
Revises: 0015_agent_run_trace_id
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0016_agent_run_session"
down_revision = "0015_agent_run_trace_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column("session_id", sa.String(length=128), nullable=True))
    op.add_column("agent_runs", sa.Column("caller_channel", sa.String(length=64), nullable=True))
    op.add_column("agent_runs", sa.Column("actor_ref", sa.String(length=128), nullable=True))
    op.create_index("ix_agent_runs_session_id", "agent_runs", ["session_id"])
    op.create_index("ix_agent_runs_caller_channel", "agent_runs", ["caller_channel"])
    op.create_index("ix_agent_runs_actor_ref", "agent_runs", ["actor_ref"])


def downgrade() -> None:
    op.drop_index("ix_agent_runs_actor_ref", table_name="agent_runs")
    op.drop_index("ix_agent_runs_caller_channel", table_name="agent_runs")
    op.drop_index("ix_agent_runs_session_id", table_name="agent_runs")
    op.drop_column("agent_runs", "actor_ref")
    op.drop_column("agent_runs", "caller_channel")
    op.drop_column("agent_runs", "session_id")
