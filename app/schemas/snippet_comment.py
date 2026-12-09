"""
Snippet comment schemas
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_COMMENT_LENGTH = 2000
MAX_COMMENT_LABELS = 50
MAX_LABEL_LENGTH = 255


def clean_labels(labels: List[str]) -> List[str]:
    """Trimmed, non-empty labels, without case-insensitive repeats, in order."""
    seen = set()
    cleaned: List[str] = []
    for label in labels:
        text = (label or "").strip()
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        cleaned.append(text)
    return cleaned


class SnippetCommentCreate(BaseModel):
    body: str = Field(..., min_length=1, max_length=MAX_COMMENT_LENGTH)
    # Empty means the comment is about the whole snippet.
    labels: List[str] = Field(default_factory=list, max_length=MAX_COMMENT_LABELS)

    @field_validator("body")
    @classmethod
    def _body_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Comment cannot be empty")
        return value

    @field_validator("labels")
    @classmethod
    def _clean_labels(cls, value: List[str]) -> List[str]:
        if any(len((label or "").strip()) > MAX_LABEL_LENGTH for label in value):
            raise ValueError(f"Labels can be at most {MAX_LABEL_LENGTH} characters")
        return clean_labels(value)


class SnippetCommentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    snippet_id: int
    user_id: Optional[int]
    author_name: str
    body: str
    labels: List[str]
    created_at: datetime


class SnippetCommentExport(BaseModel):
    """A comment as it appears in the annotation export."""

    author: str
    created_at: Optional[str]
    # "whole_snippet" (labels is empty, shown on every label row of the
    # snippet) or "labels" (about the labels listed, shown on those rows).
    scope: str
    labels: List[str]
    text: str
