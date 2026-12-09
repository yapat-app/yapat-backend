import csv
import json
from io import StringIO

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api.datasets import export_dataset_annotations
from app.api.snippet_comments import (
    add_snippet_comment,
    delete_snippet_comment,
    list_snippet_comments,
)
from app.models.annotation import Annotation
from app.models.dataset import Dataset
from app.models.embedding import EmbeddingModel, SnippetSet
from app.models.recording import Recording
from app.models.snippet import Snippet
from app.models.snippet_comment import SnippetComment
from app.models.user import User, UserRole
from app.schemas.snippet_comment import SnippetCommentCreate
from app.utils.snippet_comments import comments_for_row, comments_to_csv_text, quick_label_taxa


# ── helpers ────────────────────────────────────────────────────────────────

def _comment(labels, text="note"):
    return {
        "author": "A",
        "created_at": None,
        "scope": "labels" if labels else "whole_snippet",
        "labels": labels,
        "text": text,
    }


def test_whole_snippet_comment_goes_on_every_label_row():
    comments = [_comment([], "all")]
    assert comments_for_row(comments, "gbif:1", "Apium", {}) == comments
    assert comments_for_row(comments, "gbif:2", "Elymus", {}) == comments


def test_label_comment_goes_only_on_that_label_row():
    comments = [_comment(["Apium"], "apium")]
    assert comments_for_row(comments, "gbif:1", "Apium", {}) == comments
    assert comments_for_row(comments, "gbif:2", "Elymus", {}) == []


def test_label_matching_ignores_case_and_accepts_taxon_id():
    assert comments_for_row([_comment(["apium"])], "gbif:1", "Apium", {})
    assert comments_for_row([_comment(["gbif:1"])], "gbif:1", "Apium", {})


def test_quick_label_code_matches_its_linked_taxon():
    taxa = quick_label_taxa([{"display_name": "HYLMER", "taxon_id": "gbif:7"}, "junk"])
    assert taxa == {"hylmer": "gbif:7"}
    comments = [_comment(["HYLMER"])]
    assert comments_for_row(comments, "gbif:7", "Hyla meridionalis", taxa) == comments
    assert comments_for_row(comments, "gbif:8", "Hyla arborea", taxa) == []


def test_create_schema_trims_and_dedupes():
    body = SnippetCommentCreate(body="  hello  ", labels=[" Apium", "apium", "", "Elymus"])
    assert body.body == "hello"
    assert body.labels == ["Apium", "Elymus"]


@pytest.mark.parametrize("text", ["", "   "])
def test_create_schema_rejects_empty_comment(text):
    with pytest.raises(ValidationError):
        SnippetCommentCreate(body=text)


def test_create_schema_rejects_too_long_comment():
    with pytest.raises(ValidationError):
        SnippetCommentCreate(body="x" * 2001)


# ── endpoints ──────────────────────────────────────────────────────────────

@pytest.fixture
def world(db_session):
    """Two datasets with one snippet each, an admin and a user with no access."""
    model = EmbeddingModel(name="m", version="1", window_size=3.0, step_size=3.0, overlap=0.0)
    ds = Dataset(name="D", source_uri="dummy")
    other_ds = Dataset(name="O", source_uri="other")
    db_session.add_all([model, ds, other_ds])
    db_session.commit()

    snippets = []
    for dataset in (ds, other_ds):
        ss = SnippetSet(
            dataset_id=dataset.id,
            embedding_model_id=model.id,
            window_size=3.0,
            step_size=3.0,
            overlap=0.0,
        )
        rec = Recording(
            dataset_id=dataset.id,
            file_path=f"{dataset.name}.wav",
            file_name=f"{dataset.name}.wav",
            duration=10.0,
            sample_rate=44100,
            audio_sha256=dataset.name,
        )
        db_session.add_all([ss, rec])
        db_session.commit()
        snip = Snippet(
            recording_id=rec.id,
            snippet_set_id=ss.id,
            start_time=0.0,
            end_time=3.0,
            duration=3.0,
        )
        db_session.add(snip)
        db_session.commit()
        snippets.append(snip)

    admin = User(username="admin", hashed_password="x", full_name="Ada Admin", role=UserRole.ADMIN)
    stranger = User(username="stranger", hashed_password="x", role=UserRole.USER)
    db_session.add_all([admin, stranger])
    db_session.commit()
    return {
        "ds": ds,
        "snippet": snippets[0],
        "other_snippet": snippets[1],
        "admin": admin,
        "stranger": stranger,
    }


def test_add_then_list_newest_first(db_session, world):
    ds, snip, admin = world["ds"], world["snippet"], world["admin"]
    first = add_snippet_comment(
        ds.id, snip.id, SnippetCommentCreate(body="first"), db=db_session, current_user=admin
    )
    second = add_snippet_comment(
        ds.id,
        snip.id,
        SnippetCommentCreate(body="second", labels=["Apium"]),
        db=db_session,
        current_user=admin,
    )
    assert first.author_name == "Ada Admin"
    assert first.labels == []
    assert second.labels == ["Apium"]

    listed = list_snippet_comments(ds.id, snip.id, db=db_session, current_user=admin)
    assert [c.body for c in listed] == ["second", "first"]


def test_author_falls_back_to_username(db_session, world):
    admin = world["admin"]
    admin.full_name = None
    db_session.commit()
    comment = add_snippet_comment(
        world["ds"].id,
        world["snippet"].id,
        SnippetCommentCreate(body="hi"),
        db=db_session,
        current_user=admin,
    )
    assert comment.author_name == "admin"


def test_user_without_access_is_refused(db_session, world):
    with pytest.raises(HTTPException) as exc:
        list_snippet_comments(
            world["ds"].id, world["snippet"].id, db=db_session, current_user=world["stranger"]
        )
    assert exc.value.status_code == 403


def test_snippet_of_another_dataset_is_not_found(db_session, world):
    with pytest.raises(HTTPException) as exc:
        add_snippet_comment(
            world["ds"].id,
            world["other_snippet"].id,
            SnippetCommentCreate(body="hi"),
            db=db_session,
            current_user=world["admin"],
        )
    assert exc.value.status_code == 404


def test_only_the_author_can_delete(db_session, world):
    ds, snip, admin = world["ds"], world["snippet"], world["admin"]
    mine = add_snippet_comment(
        ds.id, snip.id, SnippetCommentCreate(body="mine"), db=db_session, current_user=admin
    )
    someone_elses = SnippetComment(
        dataset_id=ds.id, snippet_id=snip.id, user_id=None, author_name="Gone", body="old", labels=[]
    )
    db_session.add(someone_elses)
    db_session.commit()

    with pytest.raises(HTTPException) as exc:
        delete_snippet_comment(ds.id, snip.id, someone_elses.id, db=db_session, current_user=admin)
    assert exc.value.status_code == 403

    delete_snippet_comment(ds.id, snip.id, mine.id, db=db_session, current_user=admin)
    remaining = list_snippet_comments(ds.id, snip.id, db=db_session, current_user=admin)
    assert [c.body for c in remaining] == ["old"]


# ── export ─────────────────────────────────────────────────────────────────

def _export(db_session, world, fmt):
    return export_dataset_annotations(
        world["ds"].id,
        format=fmt,
        taxon_id=None,
        user_id=None,
        created_after=None,
        created_before=None,
        db=db_session,
        current_user=world["admin"],
    )


def _label_two_species_and_comment(db_session, world):
    ds, snip, admin = world["ds"], world["snippet"], world["admin"]
    db_session.add_all(
        [
            Annotation(snippet_id=snip.id, user_id=admin.id, taxon_id="gbif:1", resolved_name_snapshot="Apium"),
            Annotation(snippet_id=snip.id, user_id=admin.id, taxon_id="gbif:2", resolved_name_snapshot="Elymus"),
        ]
    )
    db_session.commit()
    add_snippet_comment(ds.id, snip.id, SnippetCommentCreate(body="whole snippet"), db=db_session, current_user=admin)
    add_snippet_comment(
        ds.id, snip.id, SnippetCommentCreate(body="about apium", labels=["Apium"]), db=db_session, current_user=admin
    )


def test_json_export_puts_comments_on_the_right_rows(db_session, world):
    _label_two_species_and_comment(db_session, world)
    rows = {r.resolved_name_snapshot: r for r in _export(db_session, world, "json")}
    assert [c.text for c in rows["Apium"].comments] == ["whole snippet", "about apium"]
    assert [c.text for c in rows["Elymus"].comments] == ["whole snippet"]
    assert rows["Apium"].comments[1].labels == ["Apium"]
    assert rows["Apium"].comments[0].author == "Ada Admin"
    assert [c.scope for c in rows["Apium"].comments] == ["whole_snippet", "labels"]
    assert rows["Apium"].comments[0].labels == []


def test_csv_export_comments_are_one_readable_line(db_session, world):
    _label_two_species_and_comment(db_session, world)
    response = _export(db_session, world, "csv")
    rows = {r["resolved_name_snapshot"]: r for r in csv.DictReader(StringIO(response.body.decode()))}
    apium = rows["Apium"]["comments"]
    assert "\n" not in apium
    parts = apium.split(" || ")
    assert parts[0].startswith("COMMENT (WHOLE SNIPPET) - Ada Admin, ") and parts[0].endswith(': "whole snippet"')
    assert parts[1].startswith("COMMENT (LABEL: Apium) - Ada Admin, ") and parts[1].endswith(': "about apium"')
    assert rows["Elymus"]["comments"].startswith("COMMENT (WHOLE SNIPPET) - ")
    assert "about apium" not in rows["Elymus"]["comments"]


def test_csv_text_for_several_labels_and_multiline_comment():
    text = comments_to_csv_text(
        [
            {**_comment(["A", "B"], 'line1\nsaid "hi"'), "created_at": "2026-12-01T10:05:00+00:00"},
            _comment([], "second"),
        ]
    )
    assert text == (
        "COMMENT (LABEL: A, B) - A, 2026-12-01 10:05: \"line1 said 'hi'\""
        " || COMMENT (WHOLE SNIPPET) - A: \"second\""
    )


def test_export_without_comments_keeps_rows_and_leaves_the_column_empty(db_session, world):
    snip, admin = world["snippet"], world["admin"]
    db_session.add(Annotation(snippet_id=snip.id, user_id=admin.id, taxon_id="gbif:1", resolved_name_snapshot="Apium"))
    db_session.commit()
    response = _export(db_session, world, "csv")
    (row,) = list(csv.DictReader(StringIO(response.body.decode())))
    assert row["comments"] == ""
    (json_row,) = _export(db_session, world, "json")
    assert json_row.comments == []


def test_empty_csv_export_lists_the_comments_header(db_session, world):
    response = _export(db_session, world, "csv")
    assert response.body.decode().strip().endswith("snippet_duration,comments")
