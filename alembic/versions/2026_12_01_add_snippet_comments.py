"""Add snippet_comments

Notes annotators leave on a snippet while labelling it, about the whole
snippet or about some of its labels. A new table, because a label save
replaces the user's annotation rows for the snippet.

Revision ID: 2026_12_01_snippet_comments
Revises: 2026_10_29_merge_heads
Create Date: 2026-12-01
"""

from alembic import op
import sqlalchemy as sa

revision = "2026_12_01_snippet_comments"
down_revision = "2026_10_29_merge_heads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "snippet_comments" in inspector.get_table_names():
        return
    op.create_table(
        "snippet_comments",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("snippet_id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("author_name", sa.String(length=255), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("labels", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["snippet_id"], ["snippets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_snippet_comments_id", "snippet_comments", ["id"])
    op.create_index(
        "ix_snippet_comments_snippet_created",
        "snippet_comments",
        ["snippet_id", "created_at"],
    )
    op.create_index("ix_snippet_comments_dataset", "snippet_comments", ["dataset_id"])


def downgrade() -> None:
    op.drop_index("ix_snippet_comments_dataset", table_name="snippet_comments")
    op.drop_index("ix_snippet_comments_snippet_created", table_name="snippet_comments")
    op.drop_index("ix_snippet_comments_id", table_name="snippet_comments")
    op.drop_table("snippet_comments")
