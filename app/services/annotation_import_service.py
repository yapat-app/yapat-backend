"""
Import annotations into a dataset from a file made by the annotation export
(CSV or JSON).

``preview`` checks every row and reports what would happen without writing
anything. ``import_annotations`` runs the same checks and saves the matching rows.

A row is imported only if it matches a snippet of this dataset: the recording is
found by file name (and path, when the file has one) and the snippet by its start
and end time. A file name shared by several recordings is not guessed; the path
picks one, otherwise the row is reported as ambiguous. Rows that don't match are
skipped and listed. New annotations are added next to the ones a snippet already
has, credited to the user who runs the import, marked source="import" and copied
into the active-learning labels the way annotations created in the app are.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core import taxonomy
from app.models.annotation import Annotation as AnnotationModel
from app.models.custom_taxonomy import CustomTaxonomy, TaxonomyStatus
from app.models.dataset import Dataset
from app.models.pam_active_learning import ALAnnotationSource, ALSnippetAnnotation
from app.models.recording import Recording
from app.models.snippet import Snippet
from app.models.team import TeamMembership
from app.models.user import User

logger = logging.getLogger(__name__)

IMPORT_SOURCE = "import"

REQUIRED_COLUMNS = (
    "recording_file_name",
    "snippet_start_time",
    "snippet_end_time",
    "taxon_id",
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_MAX_ROWS = 200_000
_MAX_ISSUES_RETURNED = 50
# Rows listed per status in a preview; the counts always cover the whole file.
_MAX_ROWS_RETURNED_PER_STATUS = 500
_MAX_TEXT_LENGTH = 255
_MAX_LABELS_RETURNED = 500
_COMMIT_BATCH_SIZE = 500
# Times in the export are the stored floats; allow for rounding in edited files.
_TIME_TOLERANCE_S = 0.001
_MAX_NAME_LENGTH = 255
# Values per SQL "IN (...)" list, so a large file never builds one huge query.
_SQL_IN_CHUNK = 1000


def _chunks(values: Iterable[Any], size: int = _SQL_IN_CHUNK) -> Iterator[List[Any]]:
    batch: List[Any] = []
    for value in values:
        batch.append(value)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _norm_name(name: str) -> str:
    """File name for comparing: NFC Unicode, extension in lower case."""
    stem, ext = os.path.splitext(unicodedata.normalize("NFC", name.strip()))
    return stem + ext.lower()


def _norm_path(path: str) -> str:
    """Path for comparing: NFC Unicode, forward slashes, extension in lower case."""
    path = unicodedata.normalize("NFC", path.strip()).replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    stem, ext = os.path.splitext(path)
    return stem + ext.lower()


def _norm_label(name: str) -> str:
    """Label name for comparing: NFC Unicode, single spaces, no case."""
    return " ".join(unicodedata.normalize("NFC", name).split()).casefold()


# The shape the database accepts for a custom label id.
_CUSTOM_ID_RE = re.compile(r"^custom:[a-f0-9-]+$")


class AnnotationImportError(ValueError):
    """The file as a whole cannot be used (not a missing row value)."""


@dataclass
class _Row:
    file_name: str
    file_path: Optional[str]
    start: float
    end: float
    taxon_id: str
    name: Optional[str]
    confidence: Optional[float]


@dataclass
class _Context:
    # normalised file name -> (recording id, normalised path) of each recording with it
    recordings: Dict[str, List[Tuple[int, str]]]
    snippets: Dict[int, List[Tuple[int, float, float, int]]]  # recording id -> (id, start, end, set id)
    existing: Set[Tuple[int, str]]  # (snippet id, taxon id) already annotated
    taxon_names: Dict[str, str]  # taxon id -> name this dataset already uses for it
    default_snippet_set_id: Optional[int]
    # (snippet id, normalised label name) already annotated, whatever the id
    existing_names: Set[Tuple[int, str]] = field(default_factory=set)


@dataclass
class _Labels:
    """Custom labels of the importing user's team, and the ones this file would add."""

    team_id: Optional[int]
    # normalised name -> (taxonomy id, name, status) of the team's labels
    team_labels: Dict[str, Tuple[str, str, str]] = field(default_factory=dict)
    # normalised name -> (taxonomy id, name) of labels this file would create
    planned: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    # source taxon id -> (taxon id to use, name, "matched" | "created") or (None, reason, None)
    remap: Dict[str, Tuple[Optional[str], str, Optional[str]]] = field(default_factory=dict)


class AnnotationImportService:
    def __init__(self, db: Session):
        self.db = db

    # -- public API ---------------------------------------------------------

    def preview(
        self, dataset_id: int, user: User, file_bytes: bytes, filename: str
    ) -> Dict[str, Any]:
        outcome = self._check(dataset_id, user, file_bytes, filename)
        return {
            "total_rows": outcome["total_rows"],
            "will_import": len(outcome["to_create"]),
            "already_exist": outcome["already_exist"],
            "no_match": outcome["no_match"],
            "invalid": outcome["invalid"],
            "rows": outcome["rows"],
            "labels": outcome["labels"],
            "labels_to_add": len(outcome["to_register"]),
        }

    def import_annotations(
        self, dataset_id: int, user: User, file_bytes: bytes, filename: str
    ) -> Dict[str, Any]:
        outcome = self._check(dataset_id, user, file_bytes, filename)
        to_create = outcome["to_create"]

        if to_create:
            try:
                # New labels first, so the annotations below point at labels that exist.
                self._register_labels(user, outcome["team_id"], outcome["to_register"])
                self.db.commit()
                for batch in _chunks(to_create, _COMMIT_BATCH_SIZE):
                    self._save_batch(dataset_id, user, batch)
                    self.db.commit()
            except IntegrityError:
                self.db.rollback()
                raise AnnotationImportError(
                    "The annotations changed while importing. Rows already saved "
                    "are kept; run the import again to add the rest."
                )

        return {
            "total_rows": outcome["total_rows"],
            "imported": len(to_create),
            "labels_added": len(outcome["to_register"]),
            "already_exist": outcome["already_exist"],
            "no_match": outcome["no_match"],
            "invalid": outcome["invalid"],
            "issues": outcome["issues"],
        }

    # -- labels from another server -----------------------------------------

    def _label_team_id(self, dataset_id: int, user: User) -> Optional[int]:
        """The team that gets labels this import adds: the dataset's team when the
        user belongs to it (or is an admin), otherwise the user's own team."""
        from app.core.permissions import check_admin, check_team_member

        team_id = (
            self.db.query(Dataset.team_id).filter(Dataset.id == dataset_id).scalar()
        )
        if team_id is not None and (
            check_admin(user) or check_team_member(user, team_id, self.db)
        ):
            return team_id
        return (
            self.db.query(TeamMembership.team_id)
            .filter(TeamMembership.user_id == user.id)
            .order_by(TeamMembership.id.asc())
            .limit(1)
            .scalar()
        )

    def _load_team_labels(self, labels: _Labels) -> None:
        for taxonomy_id, name, status in (
            self.db.query(
                CustomTaxonomy.taxonomy_id, CustomTaxonomy.name, CustomTaxonomy.status
            )
            .filter(CustomTaxonomy.team_id == labels.team_id)
            .order_by(CustomTaxonomy.id.asc())
            .all()
        ):
            labels.team_labels.setdefault(
                _norm_label(name or ""), (taxonomy_id, name, str(getattr(status, "value", status)))
            )

    def _remap_custom(
        self, row: _Row, labels: _Labels
    ) -> Tuple[Optional[str], str, Optional[str]]:
        """A custom id this server does not know. Return (id to use, name, "matched" |
        "created"), or (None, reason, None) when the row cannot be imported.

        Same name in the team: use that label's id. Otherwise the label is added
        with the file's id (a new id if that one is taken)."""
        cached = labels.remap.get(row.taxon_id)
        if cached:
            return cached

        result = self._remap_custom_uncached(row, labels)
        labels.remap[row.taxon_id] = result
        return result

    def _remap_custom_uncached(
        self, row: _Row, labels: _Labels
    ) -> Tuple[Optional[str], str, Optional[str]]:
        name = (row.name or "").strip()
        if not name or name == row.taxon_id:
            return None, (
                f"label '{row.taxon_id}' is not known here and the file has no name for it"
            ), None
        if labels.team_id is None:
            return None, "no team to add the label '%s' to" % name, None

        if not labels.team_labels:
            self._load_team_labels(labels)
        key = _norm_label(name)

        found = labels.team_labels.get(key)
        if found:
            taxonomy_id, label_name, status = found
            if status != TaxonomyStatus.ACTIVE.value:
                return None, f"label '{label_name}' exists in your team but is not active", None
            return taxonomy_id, label_name, "matched"

        planned = labels.planned.get(key)
        if planned:
            return planned[0], planned[1], "created"

        taken = {t for t, _n in labels.planned.values()}
        keep_id = (
            row.taxon_id not in taken
            and _CUSTOM_ID_RE.match(row.taxon_id) is not None
            and self.db.query(CustomTaxonomy.id)
            .filter(CustomTaxonomy.taxonomy_id == row.taxon_id)
            .first()
            is None
        )
        new_id = row.taxon_id if keep_id else f"custom:{uuid.uuid4()}"
        labels.planned[key] = (new_id, name)
        return new_id, name, "created"

    def _register_labels(
        self, user: User, team_id: Optional[int], new_labels: List[Tuple[str, str]]
    ) -> None:
        """Add the labels the file brought, the way the annotation hub adds one."""
        if not new_labels:
            return
        for taxonomy_id, name in new_labels:
            self.db.add(
                CustomTaxonomy(
                    taxonomy_id=taxonomy_id,
                    team_id=team_id,
                    created_by_user_id=user.id,
                    name=name,
                    description="Added by annotation import",
                    taxonomy_data={
                        "nodes": [
                            {
                                "id": name,
                                "name": name,
                                "rank": "label_code",
                                "metadata": {"source": IMPORT_SOURCE},
                                "children": [],
                            }
                        ]
                    },
                    status=TaxonomyStatus.ACTIVE.value,
                    is_global=False,
                )
            )
        self.db.flush()

    # -- saving -------------------------------------------------------------

    def _save_batch(
        self, dataset_id: int, user: User, batch: List[Tuple[int, _Row, str]]
    ) -> None:
        """Insert one batch of annotations and their active-learning labels in bulk."""
        default_confidence = getattr(
            AnnotationModel.__table__.c.confidence.default, "arg", None
        )
        self.db.bulk_insert_mappings(
            AnnotationModel,
            [
                {
                    "snippet_id": snippet_id,
                    "user_id": user.id,
                    "taxon_id": row.taxon_id,
                    "resolved_name_snapshot": name,
                    "confidence": (
                        row.confidence if row.confidence is not None else default_confidence
                    ),
                    "source": IMPORT_SOURCE,
                }
                for snippet_id, row, name in batch
            ],
        )
        self._mirror_batch(dataset_id, user, batch)

    def _mirror_batch(
        self, dataset_id: int, user: User, batch: List[Tuple[int, _Row, str]]
    ) -> None:
        """Copy a batch into the active-learning labels, like _mirror_to_al does for
        one annotation, but with one lookup and one insert per batch."""
        wanted = {
            (snippet_id, (name or "").strip())
            for snippet_id, _row, name in batch
            if (name or "").strip()
        }
        if not wanted:
            return

        existing = {
            (snippet_id, label)
            for snippet_id, label in self.db.query(
                ALSnippetAnnotation.snippet_id, ALSnippetAnnotation.label
            )
            .filter(
                ALSnippetAnnotation.snippet_id.in_({s for s, _l in wanted}),
                ALSnippetAnnotation.source == ALAnnotationSource.USER,
                ALSnippetAnnotation.user_id == user.id,
                ALSnippetAnnotation.model_checkpoint_id.is_(None),
            )
            .all()
        }
        mappings = [
            {
                "dataset_id": dataset_id,
                "snippet_id": snippet_id,
                "label": label,
                "source": ALAnnotationSource.USER,
                "user_id": user.id,
                "model_checkpoint_id": None,
            }
            for snippet_id, label in wanted
            if (snippet_id, label) not in existing
        ]
        if mappings:
            self.db.bulk_insert_mappings(ALSnippetAnnotation, mappings)

    # -- checking -----------------------------------------------------------

    def _check(
        self, dataset_id: int, user: User, file_bytes: bytes, filename: str
    ) -> Dict[str, Any]:
        raw_rows, numbers = self._parse(file_bytes, filename)

        # Only what the file mentions is loaded, not the whole dataset.
        file_names: Set[str] = set()
        taxon_ids: Set[str] = set()
        for raw in raw_rows:
            file_name = self._text(raw.get("recording_file_name"))
            if file_name:
                file_names.add(_norm_name(file_name))
            taxon_id = self._text(raw.get("taxon_id"))
            if taxon_id:
                taxon_ids.add(taxon_id)
        ctx = self._load_context(dataset_id, file_names, taxon_ids)

        to_create: List[Tuple[int, _Row, str]] = []
        seen: Set[Tuple[int, str]] = set()
        rows_out: List[Dict[str, Any]] = []
        listed = {"will_import": 0, "already_exist": 0, "no_match": 0, "invalid": 0}
        counts = {"already_exist": 0, "no_match": 0, "invalid": 0}
        label_stats: Dict[str, Dict[str, Any]] = {}
        taxa: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
        names_used: Dict[str, str] = {}
        labels = _Labels(team_id=self._label_team_id(dataset_id, user))

        def record(
            status: str,
            index: int,
            raw: Dict[str, Any],
            row: Optional[_Row] = None,
            name: Optional[str] = None,
            reason: Optional[str] = None,
        ) -> None:
            if status != "will_import":
                counts[status] += 1
            clip = lambda value: self._text(value)[:_MAX_TEXT_LENGTH]  # noqa: E731

            # Species summary: covers the whole file, not only the listed rows.
            taxon = clip(raw.get("taxon_id"))
            label = label_stats.setdefault(
                taxon,
                {"taxon_id": taxon, "name": None, "will_import": 0,
                 "already_exist": 0, "no_match": 0, "invalid": 0},
            )
            label[status] += 1
            label["name"] = label["name"] or clip(
                name or raw.get("resolved_name_snapshot")
            ) or None

            if listed[status] >= _MAX_ROWS_RETURNED_PER_STATUS:
                return
            listed[status] += 1
            rows_out.append(
                {
                    "row": index,
                    "status": status,
                    "recording": clip(raw.get("recording_file_name")),
                    "start": clip(raw.get("snippet_start_time")),
                    "end": clip(raw.get("snippet_end_time")),
                    "taxon_id": taxon,
                    "name": clip(name or raw.get("resolved_name_snapshot")) or None,
                    "reason": reason,
                }
            )

        for raw, index in zip(raw_rows, numbers):
            row, problem = self._read_row(raw)
            if row is None:
                record("invalid", index, raw, reason=problem or "unusable row")
                continue

            snippet_id, miss, problem = self._find_snippet(ctx, row)
            if snippet_id is None:
                record(miss or "no_match", index, raw, row, reason=problem or "no matching snippet")
                continue

            if row.taxon_id not in taxa:
                taxa[row.taxon_id] = self._resolve_taxon(row.taxon_id, user)
            resolved_name, problem = taxa[row.taxon_id]
            final_id = row.taxon_id
            note: Optional[str] = None
            if resolved_name is None and row.taxon_id.startswith("custom:"):
                # An id from another server: use the label with that name, or add it.
                final_id, resolved_name, how = self._remap_custom(row, labels)
                if final_id is None:
                    record("invalid", index, raw, row, reason=resolved_name)
                    continue
                note = (
                    f"label '{resolved_name}' already exists here under another id"
                    if how == "matched"
                    else f"label '{resolved_name}' will be added to your team"
                )
            elif resolved_name is None:
                record("invalid", index, raw, row, reason=problem or "species could not be resolved")
                continue

            # One name per species, so it cannot split into two labels: the name
            # this dataset already uses, else the taxonomy's own name, else the
            # file's name (for ids the taxonomy only echoes back).
            if final_id not in names_used:
                names_used[final_id] = ctx.taxon_names.get(final_id) or (
                    resolved_name
                    if resolved_name != final_id
                    else (row.name or resolved_name)
                )
            name = names_used[final_id]
            key = (snippet_id, final_id)
            if note and (snippet_id, _norm_label(name)) in ctx.existing_names:
                record(
                    "already_exist", index, raw, row, name,
                    reason="this snippet already has a label with this name",
                )
                continue
            if key in ctx.existing:
                record(
                    "already_exist", index, raw, row, name,
                    reason="this snippet already has this species",
                )
                continue
            if key in seen:
                record(
                    "already_exist", index, raw, row, name,
                    reason="same snippet and species as an earlier row in this file",
                )
                continue
            seen.add(key)
            to_create.append((snippet_id, replace(row, taxon_id=final_id), name))
            record("will_import", index, raw, row, name, reason=note)

        label_summary = sorted(
            label_stats.values(),
            key=lambda l: -(l["will_import"] + l["already_exist"] + l["no_match"] + l["invalid"]),
        )[:_MAX_LABELS_RETURNED]
        for item in label_summary:
            target = labels.remap.get(item["taxon_id"])
            if target and target[0] is not None:
                item["action"] = target[2]

        # Only labels that a row will actually use are added.
        used = {row.taxon_id for _snippet, row, _name in to_create}
        to_register = [
            (taxonomy_id, label_name)
            for taxonomy_id, label_name in labels.planned.values()
            if taxonomy_id in used
        ]

        issues = [
            {"row": r["row"], "reason": r["reason"]}
            for r in rows_out
            if r["status"] in ("no_match", "invalid")
        ][:_MAX_ISSUES_RETURNED]

        return {
            "total_rows": len(raw_rows),
            "to_create": to_create,
            "rows": rows_out,
            "labels": label_summary,
            "issues": issues,
            "to_register": to_register,
            "team_id": labels.team_id,
            **counts,
        }

    # -- parsing ------------------------------------------------------------

    def _parse(
        self, file_bytes: bytes, filename: str
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        """Return the rows and, for each, its number as the user sees it in the file:
        the line in a CSV (the header is line 1), the position from 1 in a JSON list."""
        if not file_bytes:
            raise AnnotationImportError("Uploaded file is empty")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
            raise AnnotationImportError(f"File exceeds the {limit_mb:.0f} MB upload limit")
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise AnnotationImportError("File must be UTF-8 text (CSV or JSON)")

        name = (filename or "").lower()
        is_json = name.endswith(".json") or (
            not name.endswith(".csv") and text.lstrip().startswith("[")
        )

        if is_json:
            try:
                data = json.loads(text)
            except ValueError:
                raise AnnotationImportError("File is not valid JSON")
            if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
                raise AnnotationImportError("JSON must be a list of annotation objects")
            rows = data
            numbers = list(range(1, len(rows) + 1))
            present = set(rows[0].keys()) if rows else set()
        else:
            reader = csv.DictReader(io.StringIO(text))
            if reader.fieldnames is None:
                raise AnnotationImportError("File has no header row")
            reader.fieldnames = [(h or "").strip() for h in reader.fieldnames]
            rows = []
            numbers = []
            for record in reader:
                rows.append(record)
                numbers.append(reader.line_num)
            present = set(reader.fieldnames)

        if not rows:
            raise AnnotationImportError("The file has no rows to import")
        if len(rows) > _MAX_ROWS:
            raise AnnotationImportError(f"File has more than {_MAX_ROWS:,} rows")

        missing = [c for c in REQUIRED_COLUMNS if c not in present]
        if missing:
            raise AnnotationImportError(
                "File is missing required column(s): " + ", ".join(missing)
            )
        return rows, numbers

    @staticmethod
    def _text(value: Any) -> str:
        return "" if value is None else str(value).strip()

    @classmethod
    def _number(cls, value: Any) -> Optional[float]:
        try:
            number = float(cls._text(value))
        except ValueError:
            return None
        return number if math.isfinite(number) else None

    def _read_row(self, raw: Dict[str, Any]) -> Tuple[Optional[_Row], Optional[str]]:
        file_name = self._text(raw.get("recording_file_name"))
        if not file_name:
            return None, "recording_file_name is empty"

        start = self._number(raw.get("snippet_start_time"))
        end = self._number(raw.get("snippet_end_time"))
        if start is None or end is None:
            return None, "snippet_start_time and snippet_end_time must be numbers"
        if start < 0 or end <= start:
            return None, "snippet_end_time must be after snippet_start_time"

        taxon_id = self._text(raw.get("taxon_id"))
        if not taxon_id:
            return None, "taxon_id is empty"

        file_path = self._text(raw.get("recording_file_path")) or None

        confidence: Optional[float] = None
        if self._text(raw.get("confidence")):
            confidence = self._number(raw.get("confidence"))
            if confidence is None or not 0 <= confidence <= 1:
                return None, "confidence must be a number between 0 and 1"

        name = self._text(raw.get("resolved_name_snapshot"))
        if len(name) > _MAX_NAME_LENGTH:
            name = ""

        return (
            _Row(file_name, file_path, start, end, taxon_id, name or None, confidence),
            None,
        )

    # -- matching -----------------------------------------------------------

    def _load_context(
        self, dataset_id: int, file_names: Set[str], taxon_ids: Set[str]
    ) -> _Context:
        """Load the recordings, snippets and labels the file refers to, and no others."""
        # The database may hold another Unicode form or extension case, so the
        # lookup is case-insensitive and tries both forms; the exact comparison
        # on the normalised names happens below.
        variants = {
            form(name).lower()
            for name in file_names
            for form in (
                lambda n: unicodedata.normalize("NFC", n),
                lambda n: unicodedata.normalize("NFD", n),
            )
        }
        recordings: Dict[str, List[Tuple[int, str]]] = {}
        recording_ids: List[int] = []
        for chunk in _chunks(sorted(variants)):
            for rec_id, file_name, file_path in (
                self.db.query(Recording.id, Recording.file_name, Recording.file_path)
                .filter(
                    Recording.dataset_id == dataset_id,
                    func.lower(func.trim(Recording.file_name)).in_(chunk),
                )
                .all()
            ):
                key = _norm_name(file_name or "")
                if key not in file_names:
                    continue
                recordings.setdefault(key, []).append((rec_id, _norm_path(file_path or "")))
                recording_ids.append(rec_id)

        snippets: Dict[int, List[Tuple[int, float, float, int]]] = {}
        existing: Set[Tuple[int, str]] = set()
        existing_names: Set[Tuple[int, str]] = set()
        for chunk in _chunks(recording_ids):
            for snip_id, rec_id, start, end, set_id in (
                self.db.query(
                    Snippet.id,
                    Snippet.recording_id,
                    Snippet.start_time,
                    Snippet.end_time,
                    Snippet.snippet_set_id,
                )
                .filter(Snippet.recording_id.in_(chunk))
                .all()
            ):
                snippets.setdefault(rec_id, []).append((snip_id, start, end, set_id))
            for snippet_id, taxon_id, label_name in (
                self.db.query(
                    AnnotationModel.snippet_id,
                    AnnotationModel.taxon_id,
                    AnnotationModel.resolved_name_snapshot,
                )
                .join(Snippet, AnnotationModel.snippet_id == Snippet.id)
                .filter(Snippet.recording_id.in_(chunk))
                .all()
            ):
                existing.add((snippet_id, taxon_id))
                if label_name:
                    existing_names.add((snippet_id, _norm_label(label_name)))

        taxon_names: Dict[str, str] = {}
        for chunk in _chunks(sorted(taxon_ids)):
            for taxon_id, name in (
                self.db.query(
                    AnnotationModel.taxon_id,
                    func.min(AnnotationModel.resolved_name_snapshot),
                )
                .join(Snippet, AnnotationModel.snippet_id == Snippet.id)
                .join(Recording, Snippet.recording_id == Recording.id)
                .filter(
                    Recording.dataset_id == dataset_id,
                    AnnotationModel.taxon_id.in_(chunk),
                )
                .group_by(AnnotationModel.taxon_id)
                .all()
            ):
                if name:
                    taxon_names[taxon_id] = name

        default_set_id = (
            self.db.query(Dataset.default_snippet_set_id)
            .filter(Dataset.id == dataset_id)
            .scalar()
        )
        return _Context(
            recordings, snippets, existing, taxon_names, default_set_id, existing_names
        )

    @staticmethod
    def _find_snippet(
        ctx: _Context, row: _Row
    ) -> Tuple[Optional[int], Optional[str], Optional[str]]:
        """Return (snippet id, None, None) or (None, "no_match" | "invalid", reason)."""
        candidates = ctx.recordings.get(_norm_name(row.file_name), [])
        if not candidates:
            return None, "no_match", f"recording '{row.file_name}' is not in this dataset"

        # The path tells recordings with the same name apart. Without a usable
        # path a name shared by several recordings is never guessed.
        chosen: Optional[int] = None
        if row.file_path:
            by_path = [c for c in candidates if c[1] == _norm_path(row.file_path)]
            if len(by_path) == 1:
                chosen = by_path[0][0]
        if chosen is None:
            if len(candidates) > 1:
                return None, "invalid", (
                    f"'{row.file_name}' matches {len(candidates)} recordings in this "
                    "dataset; add recording_file_path to choose one"
                )
            chosen = candidates[0][0]

        matches = [
            snippet
            for snippet in ctx.snippets.get(chosen, [])
            if abs(snippet[1] - row.start) <= _TIME_TOLERANCE_S
            and abs(snippet[2] - row.end) <= _TIME_TOLERANCE_S
        ]
        if not matches:
            return None, "no_match", (
                f"no snippet at {row.start:g}-{row.end:g} s in '{row.file_name}'"
            )

        # The same window can exist in more than one snippet set: prefer the
        # dataset's default set, otherwise the oldest snippet.
        matches.sort(
            key=lambda s: (0 if s[3] == ctx.default_snippet_set_id else 1, s[0])
        )
        return matches[0][0], None, None

    # -- species ------------------------------------------------------------

    def _resolve_taxon(
        self, taxon_id: str, user: User
    ) -> Tuple[Optional[str], Optional[str]]:
        """Return (name, None) when usable, else (None, reason). Same checks as creating an annotation."""
        resolved = taxonomy.resolve_taxon_id(taxon_id, db_session=self.db)
        if not resolved:
            return None, f"species '{taxon_id}' could not be resolved"

        if resolved.get("taxonomy_type") == "custom":
            problem = self._custom_taxonomy_problem(taxon_id, user)
            if problem:
                return None, problem

        name = (
            resolved.get("canonical_name")
            or resolved.get("scientific_name")
            or taxon_id
        )
        return name, None

    def _custom_taxonomy_problem(self, taxon_id: str, user: User) -> Optional[str]:
        from app.core.permissions import check_admin, check_team_member
        from app.models.custom_taxonomy import TaxonomyStatus
        from app.services.custom_taxonomy_service import get_taxonomy_by_id

        custom = get_taxonomy_by_id(taxon_id, self.db)
        if not custom:
            return f"custom taxonomy '{taxon_id}' not found"
        if custom.status != TaxonomyStatus.ACTIVE:
            return f"taxonomy '{taxon_id}' is not active"
        if not custom.is_global and not (
            check_team_member(user, custom.team_id, self.db) or check_admin(user)
        ):
            return f"no access to taxonomy '{taxon_id}'"
        return None
