"""
Snippet comment model

A note an annotator leaves on a snippet while labelling it. A comment is about
the whole snippet or about one or more of its labels:

* ``labels`` empty  -> about the whole snippet ("All" in the UI).
* ``labels`` set    -> about those labels, stored by the label text shown in
  the label section (the same strings as ``al_snippet_annotation.label``).

Comments live in their own table on purpose. A label save replaces the user's
``annotations`` and ``al_snippet_annotation`` rows for the snippet, so a note
stored on those rows would be lost on the next save.

``author_name`` keeps the name the comment was written under, so the author is
still shown after the user is deleted (``user_id`` then becomes NULL).
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Index, JSON
from sqlalchemy.sql import func

from app.database import Base


class SnippetComment(Base):
    __tablename__ = "snippet_comments"

    id = Column(Integer, primary_key=True, index=True)

    dataset_id = Column(
        Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    snippet_id = Column(
        Integer, ForeignKey("snippets.id", ondelete="CASCADE"), nullable=False
    )
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )

    author_name = Column(String(255), nullable=False)
    body = Column(Text, nullable=False)
    # Label texts the comment is about; an empty list means the whole snippet.
    labels = Column(JSON, nullable=False, default=list)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        # The label section loads one snippet's comments, newest first.
        Index("ix_snippet_comments_snippet_created", "snippet_id", "created_at"),
        # The export loads a dataset's comments.
        Index("ix_snippet_comments_dataset", "dataset_id"),
    )
