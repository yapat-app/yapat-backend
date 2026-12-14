"""
Dataset endpoints
"""

from typing import List, Optional, Literal
from datetime import datetime
from io import StringIO
import csv

import json

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
    Query,
    Response,
    UploadFile,
    File,
    Form,
)
from sqlalchemy.orm import Session
from sqlalchemy import and_, case, func
from sqlalchemy.exc import IntegrityError

from app.api.deps import get_db, get_current_active_user, get_current_admin_user
from app.models.user import User, UserRole
from app.models.quick_label_entry import QuickLabelEntry, SOURCE_PRIORITY
from app.models.annotation import Annotation as AnnotationModel
from app.models.snippet import Snippet
from app.models.recording import Recording
from app.models.embedding import (
    EmbeddingJob,
    EmbeddingJobStatus,
    SnippetSet,
    SnippetSetStatus,
)
from app.schemas.dataset import (
    Dataset,
    DatasetCreate,
    DatasetUpdate,
    DatasetCreationResponse,
    DatasetExplorerResponse,
    AvailableDatasetPath,
    AvailableDatasetPathsResponse,
    RecordingLocationsResponse,
    RecordingMetadataPreview,
    RecordingMetadataImportResult,
    ScanProgress,
    SpeciesFolder,
    AudioFile
)
from app.schemas.annotation import (
    AnnotationExport,
    AnnotationImportPreview,
    AnnotationImportResult,
)
from app.schemas.quick_label import (
    QuickLabelEntryBatchCreate,
    QuickLabelEntryResponse,
    RecentLabelResponse,
)
from app.services.dataset_service import DatasetService, ReferenceMetadataNotFound
from app.services.reference_readiness import ReferencePoolsNotReady
from app.services.dataset_ingest_service import DatasetIngestService
from app.services.recording_metadata_import_service import (
    RecordingMetadataImportService,
)
from app.services.annotation_import_service import (
    MAX_UPLOAD_BYTES as ANNOTATION_IMPORT_MAX_BYTES,
    AnnotationImportError,
    AnnotationImportService,
)
from app.utils.recording_metadata_csv import MetadataCsvError
from app.utils.dataset_response import dataset_to_dict
from app.tasks.processing_tasks import process_dataset
from app.services import scan_progress
from app.config import settings

router = APIRouter()


@router.post("/", response_model=DatasetCreationResponse, status_code=status.HTTP_201_CREATED)
def create_dataset(
        dataset_in: DatasetCreate,
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    svc = DatasetService(db)

    if current_user.role != UserRole.ADMIN and dataset_in.team_id is None:
        raise HTTPException(status_code=400, detail="team_id is required for non-admin users")

    try:
        dataset = svc.create_dataset(dataset_in, current_user)
    except ReferenceMetadataNotFound as e:
        raise HTTPException(
            status_code=400,
            detail=f"Label file not found: {e.expected_path}",
        )
    except ValueError as e:
        if str(e) == "reference_admin_only":
            raise HTTPException(
                status_code=403, detail="Only admins can create reference datasets"
            )
        if str(e) == "duplicate_dataset":
            raise HTTPException(status_code=409, detail="Dataset already exists")
        if str(e) == "team_not_found":
            raise HTTPException(status_code=404, detail="Team not found")
        if str(e) == "invalid_source_uri":
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid dataset path: {dataset_in.source_uri} does not exist or is not a directory"
            )
        raise

    # Dispatch background task for dataset processing (scanning + snippet generation)
    # Returns task ID for client tracking; None if task dispatch fails (backward compatible)
    # Queued is marked before dispatch so a fast worker's "listing" update is
    # never overwritten; if dispatch fails the card shows the failure instead.
    scan_progress.mark_queued(dataset.id)
    try:
        task = process_dataset.delay(dataset.id)
        task_id = task.id
    except Exception as exc:
        task_id = None
        scan_progress.mark_failed(dataset.id, f"Could not queue the scan: {exc}")

    dataset_response = Dataset(
        **dataset_to_dict(
            dataset,
            recording_count=0,
            is_ready_for_feed=False,
            active_scan=scan_progress.get_progress(dataset.id),
        )
    )

    return DatasetCreationResponse(
        dataset=dataset_response,
        process_task_id=task_id,
        snippet_config_id=None,
        embedding_job_id=None,
    )


@router.get("/available-paths", response_model=AvailableDatasetPathsResponse)
def list_available_dataset_paths(
        prefix: Optional[str] = Query(
            None,
            description="Browse path relative to DATA_ROOT (e.g. ChorusRF). Empty = root.",
        ),
        db: Session = Depends(get_db),
        _admin: User = Depends(get_current_admin_user),
):
    """
    List child directories on the mounted data volume (DATA_ROOT) for dataset registration.
    Pass ``prefix`` to browse nested folders (e.g. ChorusRF → PrioritySpecies). Admin only.
    """
    svc = DatasetService(db)
    result = svc.list_available_source_paths(prefix=prefix)
    return AvailableDatasetPathsResponse(
        data_root=result["data_root"],
        current_path=result["current_path"],
        parent_path=result["parent_path"],
        paths=[AvailableDatasetPath(**p) for p in result["paths"]],
    )


@router.get("/", response_model=List[Dataset])
def read_datasets(
        skip: int = 0,
        limit: int = 100,
        include_reference: bool = Query(
            False, description="Include reference-only datasets (is_reference=True) in results."
        ),
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    svc = DatasetService(db)
    datasets = svc.list_datasets(
        current_user=current_user, skip=skip, limit=limit, include_reference=include_reference
    )
    
    # Recording count, and how many of them have location + date + time, for each
    # dataset in one grouped query (the metadata count rides on the same scan).
    dataset_ids = [ds.id for ds in datasets]
    if dataset_ids:
        recording_counts = (
            db.query(
                Recording.dataset_id,
                func.count(Recording.id).label('count'),
                func.sum(case((DatasetService.hub_metadata_complete_clause(), 1), else_=0)).label('with_metadata'),
            )
            .filter(Recording.dataset_id.in_(dataset_ids))
            .group_by(Recording.dataset_id)
            .all()
        )
        count_map = {ds_id: count for ds_id, count, _ in recording_counts}
        metadata_map = {ds_id: int(with_meta or 0) for ds_id, _, with_meta in recording_counts}
    else:
        count_map = {}
        metadata_map = {}
    
    # Check feed readiness for datasets with default snippet sets
    snippet_set_ids = [ds.default_snippet_set_id for ds in datasets if ds.default_snippet_set_id]
    if snippet_set_ids:
        ready_snippet_sets = (
            db.query(SnippetSet.id)
            .filter(
                SnippetSet.id.in_(snippet_set_ids),
                SnippetSet.status == SnippetSetStatus.READY
            )
            .all()
        )
        ready_set_ids = {ss_id for (ss_id,) in ready_snippet_sets}
    else:
        ready_set_ids = set()

    # Newest pending/running embedding job per dataset (one small indexed query for
    # the whole page), so cards can show progress without a per-card job-list call.
    active_job_map: dict = {}
    if dataset_ids:
        active_jobs = (
            db.query(EmbeddingJob)
            .filter(
                EmbeddingJob.dataset_id.in_(dataset_ids),
                EmbeddingJob.status.in_(
                    [EmbeddingJobStatus.PENDING, EmbeddingJobStatus.RUNNING]
                ),
            )
            .order_by(EmbeddingJob.created_at.desc())
            .all()
        )
        for job in active_jobs:
            active_job_map.setdefault(
                job.dataset_id,
                {
                    "id": job.id,
                    "status": job.status.value,
                    "snippet_set_id": job.snippet_set_id,
                    "started_at": job.started_at,
                },
            )

    # Running, queued or failed scans, one Redis round trip for the page, so a
    # refresh finds them again (scans have no Postgres row to look up).
    active_scan_map = scan_progress.get_active_scans(dataset_ids)
    ingest_svc = DatasetIngestService(db)
    active_ingest_map = ingest_svc.active_jobs_by_dataset(dataset_ids)
    failure_map = ingest_svc.failure_counts_by_dataset(dataset_ids)

    # Convert to schema and add recording_count and feed readiness
    result = []
    for dataset in datasets:
        is_ready = (
            dataset.default_snippet_set_id is not None 
            and dataset.default_snippet_set_id in ready_set_ids
        )
        
        result.append(
            Dataset(
                **dataset_to_dict(
                    dataset,
                    recording_count=count_map.get(dataset.id, 0),
                    recordings_with_metadata=metadata_map.get(dataset.id, 0),
                    is_ready_for_feed=is_ready,
                    active_embedding_job=active_job_map.get(dataset.id),
                    active_scan=active_scan_map.get(dataset.id),
                    active_ingest_job=active_ingest_map.get(dataset.id),
                    embedding_failures=failure_map.get(dataset.id, {"recordings": 0, "snippets": 0}),
                )
            )
        )
    
    return result


@router.get("/{dataset_id}/scan-progress", response_model=ScanProgress)
def get_scan_progress(
        dataset_id: int,
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    """
    Live progress of the dataset's latest scan, polled by the dataset card.

    One Redis read (see services/scan_progress); stage is "idle" when no scan
    is known, e.g. the last one finished more than a day ago.
    """
    _require_dataset_access(DatasetService(db), dataset_id, current_user)
    return ScanProgress(**scan_progress.get_progress(dataset_id))


@router.get("/{dataset_id}/recording-locations", response_model=RecordingLocationsResponse)
def list_recording_locations(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """
    List distinct recording locations for a dataset.

    Locations are parsed from file names (PAM site codes or FNJV locality)
    and stored on ``Recording.extra_metadata['location']``.
    Existing recordings are backfilled on first request.
    """
    svc = DatasetService(db)
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    locations = svc.list_recording_locations(dataset_id)
    return RecordingLocationsResponse(locations=locations)


@router.get("/{dataset_id}", response_model=Dataset)
def read_dataset(
        dataset_id: int,
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    svc = DatasetService(db)
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    # Recording count and how many have location + date + time (one query)
    recording_count, recordings_with_metadata = (
        db.query(
            func.count(Recording.id),
            func.sum(case((DatasetService.hub_metadata_complete_clause(), 1), else_=0)),
        )
        .filter(Recording.dataset_id == dataset_id)
        .one()
    )
    recording_count = int(recording_count or 0)
    recordings_with_metadata = int(recordings_with_metadata or 0)
    
    # Check if dataset is ready for feed generation
    is_ready_for_feed = False
    if dataset.default_snippet_set_id:
        snippet_set = (
            db.query(SnippetSet)
            .filter(SnippetSet.id == dataset.default_snippet_set_id)
            .first()
        )
        if snippet_set and snippet_set.status == SnippetSetStatus.READY:
            is_ready_for_feed = True

    ingest_svc = DatasetIngestService(db)
    active_ingest_job = ingest_svc.active_jobs_by_dataset([dataset_id]).get(dataset_id)
    embedding_failures = ingest_svc.failure_counts_by_dataset([dataset_id]).get(
        dataset_id, {"recordings": 0, "snippets": 0}
    )

    return Dataset(
        **dataset_to_dict(
            dataset,
            recording_count=recording_count,
            recordings_with_metadata=recordings_with_metadata,
            is_ready_for_feed=is_ready_for_feed,
            active_ingest_job=active_ingest_job,
            embedding_failures=embedding_failures,
        )
    )


@router.patch("/{dataset_id}", response_model=Dataset)
def update_dataset(
    dataset_id: int,
    update_in: DatasetUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Update dataset metadata. Admin or team owner for the dataset's team."""
    svc = DatasetService(db)
    try:
        dataset = svc.update_dataset(dataset_id, update_in, current_user)
    except ReferenceMetadataNotFound as e:
        raise HTTPException(
            status_code=400,
            detail=f"Label file not found: {e.expected_path}",
        )
    except ReferencePoolsNotReady as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        code = str(e)
        if code == "not_found":
            raise HTTPException(status_code=404, detail="Dataset not found")
        if code in ("forbidden", "reference_admin_only"):
            raise HTTPException(status_code=403, detail="Not allowed to update this dataset")
        if code in (
            "invalid_spectrogram_f_min",
            "invalid_spectrogram_f_max",
            "spectrogram_f_max_lte_min",
            "invalid_source_uri",
            "embedding_model_not_ready",
        ):
            raise HTTPException(status_code=400, detail=code)
        raise

    recording_count = (
        db.query(func.count(Recording.id))
        .filter(Recording.dataset_id == dataset_id)
        .scalar()
    ) or 0

    is_ready_for_feed = False
    if dataset.default_snippet_set_id:
        snippet_set = (
            db.query(SnippetSet)
            .filter(SnippetSet.id == dataset.default_snippet_set_id)
            .first()
        )
        if snippet_set and snippet_set.status == SnippetSetStatus.READY:
            is_ready_for_feed = True

    return Dataset(
        **dataset_to_dict(
            dataset,
            recording_count=recording_count,
            is_ready_for_feed=is_ready_for_feed,
        )
    )


@router.get("/{dataset_id}/explorer", response_model=DatasetExplorerResponse)
def get_dataset_explorer(
        dataset_id: int,
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    """
    Get dataset structure for explorer view.
    
    Returns species (subfolders) and their audio files by scanning
    the physical directory structure of the dataset.
    
    This endpoint is useful for:
    - Previewing dataset contents before processing
    - Exploring organized datasets with species in subfolders
    - Getting a quick overview of dataset organization
    """
    svc = DatasetService(db)
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        structure = svc.get_dataset_structure(dataset)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to scan dataset structure: {str(e)}"
        )
    
    # Convert to response model
    species_list = []
    for species_data in structure['species']:
        files = [
            AudioFile(
                filename=f['filename'],
                file_path=f['file_path'],
                size=f['size']
            )
            for f in species_data['files']
        ]
        
        species_list.append(
            SpeciesFolder(
                name=species_data['name'],
                file_count=species_data['file_count'],
                files=files
            )
        )
    
    return DatasetExplorerResponse(
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        source_uri=dataset.source_uri,
        species=species_list
    )


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(
        dataset_id: int,
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    svc = DatasetService(db)
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    if not svc.user_can_manage_dataset(current_user, dataset):
        raise HTTPException(status_code=403, detail="Not authorized to delete dataset")

    svc.delete_dataset(dataset)
    return None


@router.get("/{dataset_id}/annotations/export")
def export_dataset_annotations(
        dataset_id: int,
        format: Literal["json", "csv"] = Query("json", description="Export format: json or csv"),
        taxon_id: Optional[str] = Query(None, description="Filter by taxon_id"),
        user_id: Optional[int] = Query(None, description="Filter by user_id (created_by)"),
        created_after: Optional[datetime] = Query(None, description="Filter annotations created after this datetime"),
        created_before: Optional[datetime] = Query(None, description="Filter annotations created before this datetime"),
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_active_user),
):
    """
    Export all annotations for a dataset with recording and snippet metadata.
    
    Supports filtering by:
    - taxon_id: Filter by specific taxon
    - user_id: Filter by annotation creator
    - created_after: Filter annotations created after datetime
    - created_before: Filter annotations created before datetime
    
    Returns either JSON (default) or CSV format.
    """
    # Verify dataset exists
    svc = DatasetService(db)
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    # Build query with joins
    query = (
        db.query(
            AnnotationModel.id.label('annotation_id'),
            Recording.dataset_id.label('dataset_id'),
            AnnotationModel.snippet_id,
            AnnotationModel.taxon_id,
            AnnotationModel.resolved_name_snapshot,
            AnnotationModel.confidence,
            AnnotationModel.created_at,
            AnnotationModel.user_id.label('created_by'),
            Recording.file_name.label('recording_file_name'),
            Recording.file_path.label('recording_file_path'),
            Snippet.start_time.label('snippet_start_time'),
            Snippet.end_time.label('snippet_end_time'),
            Snippet.duration.label('snippet_duration'),
        )
        .join(Snippet, AnnotationModel.snippet_id == Snippet.id)
        .join(Recording, Snippet.recording_id == Recording.id)
        .filter(Recording.dataset_id == dataset_id)
    )
    
    # Apply filters
    if taxon_id:
        query = query.filter(AnnotationModel.taxon_id == taxon_id)
    if user_id:
        query = query.filter(AnnotationModel.user_id == user_id)
    if created_after:
        query = query.filter(AnnotationModel.created_at >= created_after)
    if created_before:
        query = query.filter(AnnotationModel.created_at <= created_before)
    
    # Execute query
    results = query.all()
    
    # Convert to dict for easy processing
    annotations_data = [
        {
            'annotation_id': row.annotation_id,
            'dataset_id': row.dataset_id,
            'snippet_id': row.snippet_id,
            'taxon_id': row.taxon_id,
            'resolved_name_snapshot': row.resolved_name_snapshot,
            'confidence': row.confidence,
            'created_at': row.created_at.isoformat() if row.created_at else None,
            'created_by': row.created_by,
            'recording_file_name': row.recording_file_name,
            'recording_file_path': row.recording_file_path,
            'snippet_start_time': row.snippet_start_time,
            'snippet_end_time': row.snippet_end_time,
            'snippet_duration': row.snippet_duration,
        }
        for row in results
    ]
    
    # Return based on format
    if format == "csv":
        # Generate CSV
        if not annotations_data:
            # Return empty CSV with headers
            csv_headers = [
                'annotation_id', 'dataset_id', 'snippet_id', 'taxon_id', 
                'resolved_name_snapshot', 'confidence', 'created_at', 'created_by',
                'recording_file_name', 'recording_file_path', 'snippet_start_time',
                'snippet_end_time', 'snippet_duration'
            ]
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=csv_headers)
            writer.writeheader()
            csv_content = output.getvalue()
        else:
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=annotations_data[0].keys())
            writer.writeheader()
            writer.writerows(annotations_data)
            csv_content = output.getvalue()
        
        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=dataset_{dataset_id}_annotations.csv"
            }
        )
    else:
        # Return JSON (using Pydantic for validation)
        return [AnnotationExport(**data) for data in annotations_data]


# ── Annotation import ─────────────────────────────────────────────────────────

def _require_annotation_import_access(
    svc: DatasetService, dataset_id: int, current_user: User
):
    """Admins and team owners may import; reference datasets are never annotated."""
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not svc.user_can_manage_dataset(current_user, dataset):
        raise HTTPException(
            status_code=403, detail="Not authorized to import annotations into this dataset"
        )
    if dataset.is_reference:
        raise HTTPException(
            status_code=400,
            detail="Annotations cannot be imported into a reference dataset",
        )
    return dataset


@router.post(
    "/{dataset_id}/annotations/import/preview",
    response_model=AnnotationImportPreview,
)
def preview_annotation_import(
    dataset_id: int,
    file: UploadFile = File(..., description="Annotation export file (CSV or JSON) to preview"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """
    Dry-run an annotation import: check every row against this dataset's
    recordings and snippets and return counts with reasons. No DB writes.
    """
    svc = DatasetService(db)
    _require_annotation_import_access(svc, dataset_id, current_user)

    try:
        return AnnotationImportService(db).preview(
            dataset_id,
            current_user,
            # One byte over the limit is enough to tell the file is too big.
            file.file.read(ANNOTATION_IMPORT_MAX_BYTES + 1),
            file.filename or "",
        )
    except AnnotationImportError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post(
    "/{dataset_id}/annotations/import",
    response_model=AnnotationImportResult,
)
def import_annotations(
    dataset_id: int,
    file: UploadFile = File(..., description="Annotation export file (CSV or JSON) to import"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """
    Import annotations from a file produced by the annotation export. Only rows
    that match an existing snippet are added, next to the annotations already
    there; the rest are skipped and reported.
    """
    svc = DatasetService(db)
    _require_annotation_import_access(svc, dataset_id, current_user)

    try:
        return AnnotationImportService(db).import_annotations(
            dataset_id,
            current_user,
            # One byte over the limit is enough to tell the file is too big.
            file.file.read(ANNOTATION_IMPORT_MAX_BYTES + 1),
            file.filename or "",
        )
    except AnnotationImportError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Recording metadata CSV import ─────────────────────────────────────────────

def _read_metadata_upload(file: UploadFile) -> bytes:
    """Shared validation for the two metadata-CSV endpoints. Returns the bytes."""
    name = (file.filename or "").lower()
    if not (name.endswith(".csv") or (file.content_type or "").startswith("text/")):
        raise HTTPException(status_code=400, detail="Upload must be a .csv file")

    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(file_bytes) > settings.RECORDING_METADATA_MAX_UPLOAD_BYTES:
        limit_mb = settings.RECORDING_METADATA_MAX_UPLOAD_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=400, detail=f"File exceeds the {limit_mb:.0f} MB upload limit"
        )
    return file_bytes


def _require_dataset_access(
    svc: DatasetService, dataset_id: int, current_user: User
):
    dataset = svc.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not svc.user_can_access_dataset(current_user, dataset_id):
        raise HTTPException(status_code=403, detail="Not authorized for this dataset")
    return dataset


@router.post(
    "/{dataset_id}/recordings/metadata/preview",
    response_model=RecordingMetadataPreview,
)
def preview_recording_metadata(
    dataset_id: int,
    file: UploadFile = File(..., description="Recording-metadata CSV to preview"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """
    Dry-run a recording-metadata CSV: parse, match rows to recordings by
    ``file_name``, and return counts + distinct locations. No DB writes.
    """
    svc = DatasetService(db)
    _require_dataset_access(svc, dataset_id, current_user)

    file_bytes = _read_metadata_upload(file)
    import_svc = RecordingMetadataImportService(db)
    try:
        return import_svc.preview(dataset_id, file_bytes)
    except MetadataCsvError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post(
    "/{dataset_id}/recordings/metadata/import",
    response_model=RecordingMetadataImportResult,
)
def import_recording_metadata(
    dataset_id: int,
    file: UploadFile = File(..., description="Recording-metadata CSV to import"),
    location_overrides: Optional[str] = Form(
        None,
        description='Optional JSON map of original location -> replacement, e.g. {"Alto Cuieiras":"Reserva Ducke"}',
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """
    Commit a recording-metadata CSV: normalize + merge into
    ``Recording.extra_metadata`` (merge, never replace), applying optional
    location renames.
    """
    svc = DatasetService(db)
    _require_dataset_access(svc, dataset_id, current_user)

    overrides: dict = {}
    if location_overrides:
        try:
            overrides = json.loads(location_overrides)
        except (json.JSONDecodeError, ValueError):
            raise HTTPException(
                status_code=400, detail="location_overrides is not valid JSON"
            )
        if not isinstance(overrides, dict):
            raise HTTPException(
                status_code=400,
                detail="location_overrides must be a JSON object (original -> replacement)",
            )

    file_bytes = _read_metadata_upload(file)
    import_svc = RecordingMetadataImportService(db)
    try:
        return import_svc.import_metadata(dataset_id, file_bytes, overrides)
    except MetadataCsvError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Quick Labels ────────────────────────────────────────────────────────────

@router.get("/{dataset_id}/quick-labels")
def get_quick_labels(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Return dataset quick labels. Falls back to active checkpoint species list if not configured."""
    from app.models.dataset import Dataset as DatasetModel
    from app.models.pam_active_learning import ALModelFamilyState, ALModelCheckpoint
    from app.services.pam_al._checkpoint_helpers import list_active_family_checkpoints, load_species_from_label_config

    dataset = db.query(DatasetModel).filter(DatasetModel.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    if dataset.quick_labels is not None:
        return dataset.quick_labels

    # Fallback: pre-populate from active checkpoint species list (read-only, not persisted)
    checkpoints = list_active_family_checkpoints(db, dataset_id=dataset_id)
    for ckpt in checkpoints:
        if ckpt.label_config_path:
            try:
                species = load_species_from_label_config(ckpt.label_config_path)
                return [
                    {
                        "taxon_id": f"local:{s.lower().replace(' ', '_')[:120]}",
                        "display_name": s,
                    }
                    for s in species
                ]
            except Exception:
                continue
    return []


@router.put("/{dataset_id}/quick-labels")
def put_quick_labels(
    dataset_id: int,
    body: List[dict],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Replace the dataset's quick label list."""
    from app.models.dataset import Dataset as DatasetModel

    dataset = db.query(DatasetModel).filter(DatasetModel.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    cleaned = [
        {"taxon_id": str(item["taxon_id"]), "display_name": str(item["display_name"])}
        for item in body
        if isinstance(item, dict) and item.get("taxon_id") and item.get("display_name")
    ]
    dataset.quick_labels = cleaned
    db.commit()
    return cleaned


# ── Runtime quick labels (personal + dataset-wide) ──────────────────────────
#
# Separate from the curated `datasets.quick_labels` column above: these are
# labels that entered the palette while annotating — today a participant
# picking a species from the GBIF search box. Rows with user_id NULL are
# dataset-wide and reserved for the Ontology Engineering service.


def _require_dataset(db: Session, dataset_id: int) -> "DatasetModel":
    from app.models.dataset import Dataset as DatasetModel

    dataset = db.query(DatasetModel).filter(DatasetModel.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return dataset


def _visible_quick_label_entries(
    db: Session, dataset_id: int, user_id: int
) -> List[QuickLabelEntryResponse]:
    """The caller's own entries plus every dataset-wide entry, ordered so that
    hand-picked labels stay ahead of a bulk OE import, newest first within each
    group."""
    from sqlalchemy import or_

    rows = (
        db.query(QuickLabelEntry)
        .filter(
            QuickLabelEntry.dataset_id == dataset_id,
            or_(
                QuickLabelEntry.user_id == user_id,
                QuickLabelEntry.user_id.is_(None),
            ),
        )
        .all()
    )

    def sort_key(row: QuickLabelEntry):
        # created_at is NULL only for rows written by a backend that predates
        # the server_default; treat those as oldest.
        created = row.created_at.timestamp() if row.created_at else 0.0
        return (SOURCE_PRIORITY.get(row.source, 1), -created, -row.id)

    rows.sort(key=sort_key)
    return [
        QuickLabelEntryResponse(
            id=row.id,
            taxon_id=row.taxon_id,
            display_name=row.display_name,
            rank=row.rank,
            source=row.source,
            created_at=row.created_at,
            owned=row.user_id == user_id,
        )
        for row in rows
    ]


@router.get(
    "/{dataset_id}/quick-labels/mine",
    response_model=List[QuickLabelEntryResponse],
)
def get_my_quick_labels(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Quick labels added at annotation time and visible to this user."""
    _require_dataset(db, dataset_id)
    return _visible_quick_label_entries(db, dataset_id, current_user.id)


@router.post(
    "/{dataset_id}/quick-labels/mine",
    response_model=List[QuickLabelEntryResponse],
)
def add_my_quick_labels(
    dataset_id: int,
    body: QuickLabelEntryBatchCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Add labels to the caller's personal palette and return the full visible list.

    Idempotent: a taxon_id already present is left exactly as it was, so the
    original source and created_at survive a re-pick. Accepts a list because an
    Ontology Engineering label space arrives all at once; a GBIF pick just
    sends one item.
    """
    _require_dataset(db, dataset_id)

    existing = {
        taxon_id
        for (taxon_id,) in db.query(QuickLabelEntry.taxon_id).filter(
            QuickLabelEntry.dataset_id == dataset_id,
            QuickLabelEntry.user_id == current_user.id,
        )
    }

    seen_in_request = set()
    for item in body.labels:
        if item.taxon_id in existing or item.taxon_id in seen_in_request:
            continue
        seen_in_request.add(item.taxon_id)
        # One savepoint per row so a concurrent insert of the same taxon_id
        # loses only that row rather than the whole batch.
        try:
            with db.begin_nested():
                db.add(
                    QuickLabelEntry(
                        dataset_id=dataset_id,
                        user_id=current_user.id,
                        taxon_id=item.taxon_id,
                        display_name=item.display_name,
                        rank=item.rank,
                        source=item.source,
                    )
                )
        except IntegrityError:
            pass  # another request already inserted it; that row wins

    db.commit()
    return _visible_quick_label_entries(db, dataset_id, current_user.id)


@router.get(
    "/{dataset_id}/quick-labels/recent",
    response_model=List[RecentLabelResponse],
)
def get_my_recent_labels(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Distinct labels from the caller's latest annotations on this dataset,
    newest first.

    The window counts annotations, not labels (see RECENT_LABELS_WINDOW), so a
    site with few species yields a short row without any per-dataset tuning.
    Only the caller's own USER rows count: imported ground truth says nothing
    about what this annotator is currently hearing.
    """
    from app.models.pam_active_learning import ALSnippetAnnotation, ALAnnotationSource

    _require_dataset(db, dataset_id)

    rows = (
        db.query(ALSnippetAnnotation.label, ALSnippetAnnotation.created_at)
        .filter(
            ALSnippetAnnotation.dataset_id == dataset_id,
            ALSnippetAnnotation.user_id == current_user.id,
            ALSnippetAnnotation.source == ALAnnotationSource.USER,
        )
        .order_by(ALSnippetAnnotation.created_at.desc(), ALSnippetAnnotation.id.desc())
        .limit(settings.RECENT_LABELS_WINDOW)
        .all()
    )

    # Case-insensitive dedupe to match how the chip list dedupes; rows are
    # newest first, so the first spelling seen is the most recent one.
    seen = set()
    recent = []
    for label, created_at in rows:
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        recent.append(RecentLabelResponse(label=label, last_used_at=created_at))
    return recent


@router.delete("/{dataset_id}/quick-labels/mine", status_code=status.HTTP_204_NO_CONTENT)
def delete_my_quick_label(
    dataset_id: int,
    taxon_id: str = Query(..., description="Namespaced taxon ID, e.g. gbif:2480932"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Remove one of the caller's own entries.

    Dataset-wide entries are not deletable here — hiding those per user would
    need a separate suppression table, which nothing currently needs.
    """
    _require_dataset(db, dataset_id)

    deleted = (
        db.query(QuickLabelEntry)
        .filter(
            QuickLabelEntry.dataset_id == dataset_id,
            QuickLabelEntry.user_id == current_user.id,
            QuickLabelEntry.taxon_id == taxon_id,
        )
        .delete(synchronize_session=False)
    )
    db.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Quick label not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
