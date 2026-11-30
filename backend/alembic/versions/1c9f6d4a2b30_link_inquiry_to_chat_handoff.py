"""link inquiry to verified chat handoff

Revision ID: 1c9f6d4a2b30
Revises: 8d2a3b7c1e90
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "1c9f6d4a2b30"
down_revision: str | None = "8d2a3b7c1e90"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "inquiries",
        sa.Column("handoff_message_id", sa.Integer(), nullable=True),
    )
    op.create_foreign_key(
        "fk_inquiries_handoff_message_id_chat_messages",
        "inquiries",
        "chat_messages",
        ["handoff_message_id"],
        ["id"],
    )
    op.create_unique_constraint(
        "uq_inquiries_handoff_message_id",
        "inquiries",
        ["handoff_message_id"],
    )


def downgrade() -> None:
    op.drop_constraint("uq_inquiries_handoff_message_id", "inquiries", type_="unique")
    op.drop_constraint(
        "fk_inquiries_handoff_message_id_chat_messages",
        "inquiries",
        type_="foreignkey",
    )
    op.drop_column("inquiries", "handoff_message_id")
