"""
Saving labels in the annotation hub on a snippet that other users have labelled.

The hub sends every label shown on the snippet (all users'), and a snippet holds
each taxon once, whoever added it. Saving must not try to add another user's
label again (that failed the whole save with a duplicate key).
"""

from types import SimpleNamespace

import pytest

from app.core import taxonomy
from app.models.annotation import Annotation
from app.models.dataset import Dataset
from app.models.embedding import EmbeddingModel, SnippetSet
from app.models.recording import Recording
from app.models.snippet import Snippet
from app.models.user import User, UserRole
from app.services.pam_al.service import PAMActiveLearningService

NAMES = {"gbif:1": "Gigatitan", "gbif:2": "Esonius", "gbif:3": "Viana"}


@pytest.fixture
def hub(db_session, monkeypatch):
    def resolve(taxon_id, db_session=None):
        name = NAMES.get(taxon_id)
        return {"taxon_id": taxon_id, "canonical_name": name} if name else None

    monkeypatch.setattr(taxonomy, "resolve_taxon_id", resolve)

    first = User(username="annotator", hashed_password="x", role=UserRole.USER)
    second = User(username="admin", hashed_password="x", role=UserRole.ADMIN)
    # Quick labels link the button text the hub sends to a taxon.
    ds = Dataset(
        name="D",
        source_uri="d",
        quick_labels=[
            {"taxon_id": tid, "display_name": name} for tid, name in NAMES.items()
        ],
    )
    model = EmbeddingModel(
        name="birdnet", version="2.4", window_size=3.0, step_size=3.0, overlap=0.0
    )
    db_session.add_all([first, second, ds, model])
    db_session.commit()

    ss = SnippetSet(
        dataset_id=ds.id, embedding_model_id=model.id,
        window_size=3.0, step_size=3.0, overlap=0.0,
    )
    db_session.add(ss)
    db_session.commit()
    rec = Recording(
        dataset_id=ds.id, file_path="a.wav", file_name="a.wav",
        duration=10.0, sample_rate=44100,
    )
    db_session.add(rec)
    db_session.commit()
    snip = Snippet(
        recording_id=rec.id, snippet_set_id=ss.id,
        start_time=0.0, end_time=3.0, duration=3.0,
    )
    db_session.add(snip)
    db_session.commit()

    svc = PAMActiveLearningService(db_session)

    def save(user, *labels):
        svc._try_store_final_annotations(
            dataset_id=ds.id, snippet_id=snip.id, labels=list(labels), user_id=user.id
        )
        db_session.commit()

    def stored():
        return {
            (a.resolved_name_snapshot, a.user_id)
            for a in db_session.query(Annotation).filter(Annotation.snippet_id == snip.id)
        }

    return SimpleNamespace(db=db_session, first=first, second=second, snip=snip,
                           save=save, stored=stored)


def test_a_second_user_can_add_a_label_to_a_snippet_another_user_labelled(hub):
    hub.save(hub.first, "Gigatitan", "Esonius")
    # The hub sends all labels on the snippet plus the new one.
    hub.save(hub.second, "Gigatitan", "Esonius", "Viana")

    assert hub.stored() == {
        ("Gigatitan", hub.first.id),
        ("Esonius", hub.first.id),
        ("Viana", hub.second.id),
    }


def test_another_users_labels_are_never_removed_or_taken_over(hub):
    hub.save(hub.first, "Gigatitan")
    hub.save(hub.second, "Gigatitan", "Viana")
    # The second user drops their own label; the first user's stays theirs.
    hub.save(hub.second, "Gigatitan")

    assert hub.stored() == {("Gigatitan", hub.first.id)}


def test_a_label_the_user_removes_is_deleted(hub):
    hub.save(hub.first, "Gigatitan", "Viana")
    hub.save(hub.first, "Viana")
    assert hub.stored() == {("Viana", hub.first.id)}


def test_two_labels_for_the_same_taxon_are_stored_once(hub):
    hub.save(hub.first, "Gigatitan", "gigatitan")
    assert hub.stored() == {("Gigatitan", hub.first.id)}
