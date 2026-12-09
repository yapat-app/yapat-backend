"""
Snippet comments in the annotation export.

The export has one row per label (annotation). A comment about the whole
snippet goes on every label row of that snippet; a comment about some labels
goes on those labels' rows only.

A comment stores the label text shown in the label section. An annotation row
has a ``taxon_id`` and a ``resolved_name_snapshot``, which can differ from that
text (a quick label "HYLMER" linked to a GBIF taxon is saved under the taxon's
name). A label therefore matches a row when it equals the row's name or taxon
id, or when it is a quick label linked to the row's taxon id.
"""

from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

SCOPE_WHOLE_SNIPPET = "whole_snippet"
SCOPE_LABELS = "labels"


def quick_label_taxa(quick_labels: Optional[Iterable[Any]]) -> Dict[str, str]:
    """Quick-label text (lower case) -> the taxon id it is linked to."""
    taxa: Dict[str, str] = {}
    for item in quick_labels or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("display_name") or "").strip().lower()
        taxon_id = str(item.get("taxon_id") or "").strip()
        if name and taxon_id:
            taxa[name] = taxon_id
    return taxa


def label_matches_row(
    label: str,
    taxon_id: str,
    resolved_name: str,
    taxa_by_label: Mapping[str, str],
) -> bool:
    key = (label or "").strip().lower()
    if not key:
        return False
    if key in ((resolved_name or "").strip().lower(), (taxon_id or "").strip().lower()):
        return True
    linked = taxa_by_label.get(key)
    return linked is not None and linked == taxon_id


def comments_for_row(
    comments: Sequence[Mapping[str, Any]],
    taxon_id: str,
    resolved_name: str,
    taxa_by_label: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """The snippet's comments that belong on this label's export row.

    ``comments`` are export dicts (see ``export_comment``) of one snippet.
    """
    return [
        dict(comment)
        for comment in comments
        if not comment["labels"]
        or any(
            label_matches_row(label, taxon_id, resolved_name, taxa_by_label)
            for label in comment["labels"]
        )
    ]


def export_comment(comment: Any) -> Dict[str, Any]:
    """A SnippetComment row as it is written into the export."""
    created_at = getattr(comment, "created_at", None)
    labels = list(comment.labels or [])
    return {
        "author": comment.author_name,
        "created_at": created_at.isoformat() if created_at else None,
        # "whole_snippet": about the snippet, shown on every label row.
        # "labels": about the labels listed in ``labels`` only.
        "scope": SCOPE_LABELS if labels else SCOPE_WHOLE_SNIPPET,
        "labels": labels,
        "text": comment.body,
    }


def _short_time(iso: Optional[str]) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def comments_to_csv_text(comments: Sequence[Mapping[str, Any]]) -> str:
    """One clearly marked line for the CSV ``comments`` cell.

    Every comment starts with COMMENT and what it is about, then who wrote it
    and when, and its text is in double quotes; comments are separated by " || ":

        COMMENT (WHOLE SNIPPET) - Ada, 2026-12-01 10:00: "tes 1" || COMMENT (LABEL: Apium) - Ada, 2026-12-01 10:05: "about apium"

    A whole-snippet comment does not list labels or the snippet id: the row
    already has the snippet_id column.

    It is the last column and one line, so it shows in full without widening
    the column. The JSON export keeps the structured form.
    """
    parts = []
    for comment in comments:
        if comment.get("scope", SCOPE_LABELS if comment["labels"] else SCOPE_WHOLE_SNIPPET) == SCOPE_WHOLE_SNIPPET:
            scope = "WHOLE SNIPPET"
        else:
            scope = "LABEL: " + ", ".join(comment["labels"])
        when = _short_time(comment.get("created_at"))
        who = f"{comment['author']}, {when}" if when else comment["author"]
        # Quotes mark where the text starts and ends, so none inside it.
        text = " ".join(str(comment["text"]).split()).replace('"', "'")
        parts.append(f'COMMENT ({scope}) - {who}: "{text}"')
    return " || ".join(parts)
