"""add chat handoff ticket payload

Revision ID: 8d2a3b7c1e90
Revises: 4f7c6a9b8d10
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "8d2a3b7c1e90"
down_revision: str | None = "4f7c6a9b8d10"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("chat_messages", sa.Column("handoff_ticket", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("chat_messages", "handoff_ticket")
