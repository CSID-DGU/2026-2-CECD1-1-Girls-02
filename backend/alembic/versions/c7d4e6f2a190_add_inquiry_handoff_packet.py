"""add structured inquiry handoff packet

Revision ID: c7d4e6f2a190
Revises: 1c9f6d4a2b30
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "c7d4e6f2a190"
down_revision: str | None = "1c9f6d4a2b30"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("inquiries", sa.Column("handoff_packet", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("inquiries", "handoff_packet")
