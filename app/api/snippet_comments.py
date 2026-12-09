"""
Snippet comment endpoints

Mounted under /api/datasets: a comment always belongs to a snippet of a
dataset, and the caller needs access to that dataset.
"""

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_current_active_user
from app.models.recording import Recording
from app.models.snippet import Snippet
from app.models.snippet_comment import SnippetComment
from app.models.user import User
from app.schemas.snippet_comment import SnippetCommentCreate, SnippetCommentResponse
from app.services.dataset_service import DatasetService

router = APIRouter()


def _require_snippet_in_dataset(
    db: Session, dataset_id: int, snippet_id: int, current_user: User
) -> None:
    svc = DatasetService(db)
    if svc.get_dataset(dataset_id) is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not svc.user_can_access_dataset(current_user, dataset_id):
        raise HTTPException(status_code=403, detail="Not authorized for this dataset")
    in_dataset = (
        db.query(Snippet.id)
        .join(Recording, Snippet.recording_id == Recording.id)
        .filter(Snippet.id == snippet_id, Recording.dataset_id == dataset_id)
        .first()
    )
    if in_dataset is None:
        raise HTTPException(status_code=404, detail="Snippet not found in this dataset")


@router.get(
    "/{dataset_id}/snippets/{snippet_id}/comments",
    response_model=List[SnippetCommentResponse],
)
def list_snippet_comments(
    dataset_id: int,
    snippet_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """All comments on a snippet, newest first."""
    _require_snippet_in_dataset(db, dataset_id, snippet_id, current_user)
    return (
        db.query(SnippetComment)
        .filter(
            SnippetComment.dataset_id == dataset_id,
            SnippetComment.snippet_id == snippet_id,
        )
        .order_by(SnippetComment.created_at.desc(), SnippetComment.id.desc())
        .all()
    )


@router.post(
    "/{dataset_id}/snippets/{snippet_id}/comments",
    response_model=SnippetCommentResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_snippet_comment(
    dataset_id: int,
    snippet_id: int,
    body: SnippetCommentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Add a comment about the whole snippet (no labels) or about some labels."""
    _require_snippet_in_dataset(db, dataset_id, snippet_id, current_user)
    comment = SnippetComment(
        dataset_id=dataset_id,
        snippet_id=snippet_id,
        user_id=current_user.id,
        author_name=(current_user.full_name or "").strip() or current_user.username,
        body=body.body,
        labels=body.labels,
    )
    db.add(comment)
    db.commit()
    db.refresh(comment)
    return comment


@router.delete(
    "/{dataset_id}/snippets/{snippet_id}/comments/{comment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_snippet_comment(
    dataset_id: int,
    snippet_id: int,
    comment_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Delete one of the caller's own comments."""
    _require_snippet_in_dataset(db, dataset_id, snippet_id, current_user)
    comment = (
        db.query(SnippetComment)
        .filter(
            SnippetComment.id == comment_id,
            SnippetComment.dataset_id == dataset_id,
            SnippetComment.snippet_id == snippet_id,
        )
        .first()
    )
    if comment is None:
        raise HTTPException(status_code=404, detail="Comment not found")
    if comment.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You can only delete your own comments")
    db.delete(comment)
    db.commit()
    return None
