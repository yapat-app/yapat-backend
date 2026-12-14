"""
Annotation model
"""

from sqlalchemy import (
    Column, Integer, String, DateTime, ForeignKey,
    Text, JSON, Float, CheckConstraint, UniqueConstraint, event
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database import Base


# --- CHECK CONSTRAINT (PostgreSQL only) -----------------------------------

# pattern: namespace:key (key = digits or alphanumeric/underscore/hyphen) or custom:uuid
valid_taxon_constraint = CheckConstraint(
    "taxon_id ~ '^([a-z]+:[a-zA-Z0-9_-]+|custom:[a-f0-9-]+)$'",
    name="valid_taxon_id_format",
)


# Remove the constraint entirely when creating tables on SQLite
@event.listens_for(Base.metadata, "before_create")
def remove_taxon_constraint_if_sqlite(target, connection, **kw):
    if connection.dialect.name == "sqlite":
        table = Annotation.__table__
        if valid_taxon_constraint in table.constraints:
            table.constraints.remove(valid_taxon_constraint)


# --- MODEL ----------------------------------------------------------------

class Annotation(Base):
    __tablename__ = "annotations"

    id = Column(Integer, primary_key=True, index=True)
    snippet_id = Column(Integer, ForeignKey("snippets.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    # Which embedding model the user had selected when they made this label. It
    # is a record only: annotations belong to the clip, so every model sharing
    # the snippet set sees them.
    embedding_model_id = Column(
        Integer,
        ForeignKey("embedding_models.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # How the label got onto this clip: "manual" (a person labelled this clip),
    # "auto_shared" (copied from an overlapping clip of another snippet set) or
    # "reviewed_shared" (a person accepted or relabelled a shared suggestion).
    # Only manual labels are shared on; see app/services/label_sharing.py.
    origin = Column(String(20), nullable=False, default="manual", server_default="manual")
    # For shared labels: the manual label this one was copied from.
    derived_from_id = Column(
        Integer,
        ForeignKey("annotations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    taxon_id = Column(String(255), nullable=False, index=True)
    resolved_name_snapshot = Column(String(255), nullable=False)

    confidence = Column(Float, nullable=True, default=0.8)
    notes = Column(Text, nullable=True)
    extra_metadata = Column(JSON, nullable=True)
    # Where the annotation came from. NULL = created in the app; "import" =
    # imported from a file. Kept in the database only, not exposed by the API.
    source = Column(String(32), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    snippet = relationship("Snippet", back_populates="annotations")
    user = relationship("User", back_populates="annotations", foreign_keys=[user_id])

    __table_args__ = (
        valid_taxon_constraint,
        UniqueConstraint("snippet_id", "taxon_id", name="uq_annotations_snippet_taxon"),
    )
