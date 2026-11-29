"""store experimental composite research score separately from released signal

Revision ID: 4ac0f982df31
Revises: 01704e36db5e
Create Date: 2026-11-29
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "4ac0f982df31"
down_revision: Union[str, Sequence[str], None] = "01704e36db5e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("signals", sa.Column("research_score", sa.Float(), nullable=True))
    op.add_column("signals", sa.Column("research_score_version", sa.String(length=100), nullable=True))
    op.add_column("signals", sa.Column("research_score_weights", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("signals", "research_score_version")
    op.drop_column("signals", "research_score_weights")
    op.drop_column("signals", "research_score")
