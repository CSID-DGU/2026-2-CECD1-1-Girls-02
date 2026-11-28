"""add AI latency tracing

Revision ID: 4f7c6a9b8d10
Revises: 2a1f0c9d7e31
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "4f7c6a9b8d10"
down_revision: str | None = "2a1f0c9d7e31"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "ai_generation_logs",
        sa.Column("retrieval_latency_ms", sa.Integer(), nullable=True),
    )
    op.add_column(
        "ai_generation_logs",
        sa.Column("context_latency_ms", sa.Integer(), nullable=True),
    )
    op.add_column(
        "ai_generation_logs",
        sa.Column("orchestration_latency_ms", sa.Integer(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("ai_generation_logs", "orchestration_latency_ms")
    op.drop_column("ai_generation_logs", "context_latency_ms")
    op.drop_column("ai_generation_logs", "retrieval_latency_ms")
