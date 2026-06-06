from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.deps import get_current_user, get_patient_for_user
from app.models.documents import Document, DocumentStatus
from app.models.observations import Observation
from app.models.user import User
from app.services.document_extraction import extract_from_file

router = APIRouter(prefix="/api/patients/{patient_id}/documents", tags=["documents"])


@router.get("")
def list_documents(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    stmt = select(Document).where(Document.patient_id == patient_id).order_by(Document.created_at.desc())
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "content_type": d.content_type,
            "size_bytes": d.size_bytes,
            "status": d.status.value,
            "extraction_summary": d.extraction_summary,
            "error_message": d.error_message,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in db.scalars(stmt).all()
    ]


@router.post("", status_code=status.HTTP_201_CREATED)
def upload_document(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    file: UploadFile = File(...),
):
    patient = get_patient_for_user(user, patient_id, db)

    allowed = {"application/pdf", "image/png", "image/jpeg", "image/jpg", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type: {file.content_type}",
        )

    settings = get_settings()
    upload_dir = settings.upload_path() / f"patient_{patient.id}"
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid4().hex}_{Path(file.filename or 'upload').name}"
    dest = upload_dir / safe_name
    data = file.file.read()
    dest.write_bytes(data)

    doc = Document(
        patient_id=patient.id,
        uploaded_by_id=user.id,
        filename=file.filename or safe_name,
        content_type=file.content_type or "application/octet-stream",
        size_bytes=len(data),
        storage_path=str(dest),
        status=DocumentStatus.processing,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Run extraction synchronously for the prototype. In production this
    # would dispatch to a worker (Celery / RQ / Cloud Run job).
    try:
        result = extract_from_file(dest, doc.content_type)
        for obs_data in result["observations"]:
            db.add(Observation(patient_id=patient.id, document_id=doc.id, **obs_data))
        doc.extraction_summary = result["summary"]
        doc.status = DocumentStatus.extracted
        db.commit()
        db.refresh(doc)
    except Exception as e:
        doc.status = DocumentStatus.failed
        doc.error_message = str(e)[:1000]
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Extraction failed: {e}",
        ) from e

    return {
        "id": doc.id,
        "status": doc.status.value,
        "extraction_summary": doc.extraction_summary,
        "observation_count": len(result["observations"]),
    }


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    patient_id: int,
    document_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    doc = db.get(Document, document_id)
    if not doc or doc.patient_id != patient_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    try:
        Path(doc.storage_path).unlink(missing_ok=True)
    except OSError:
        pass
    db.delete(doc)
    db.commit()


@router.post("/{document_id}/reextract")
def reextract_document(
    patient_id: int,
    document_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    """Re-run the LLM extraction on a stored document.

    Removes prior observations linked to the document, then re-extracts
    against the *current* prompt + LLM provider config. Useful when the
    extraction schema has been extended (e.g. new categories added) and
    you want existing uploads to backfill the new fields.
    """
    patient = get_patient_for_user(user, patient_id, db)
    doc = db.get(Document, document_id)
    if not doc or doc.patient_id != patient_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    path = Path(doc.storage_path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Original file is no longer on disk — cannot re-extract.",
        )

    # Drop the previous extraction's observations so we don't double-count.
    removed = db.query(Observation).filter(Observation.document_id == doc.id).delete()
    doc.status = DocumentStatus.processing
    doc.error_message = None
    db.commit()

    try:
        result = extract_from_file(path, doc.content_type)
        for obs_data in result["observations"]:
            db.add(Observation(patient_id=patient.id, document_id=doc.id, **obs_data))
        doc.extraction_summary = result["summary"]
        doc.status = DocumentStatus.extracted
        db.commit()
        db.refresh(doc)
    except Exception as e:
        doc.status = DocumentStatus.failed
        doc.error_message = str(e)[:1000]
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Re-extraction failed: {e}",
        ) from e

    return {
        "id": doc.id,
        "status": doc.status.value,
        "extraction_summary": doc.extraction_summary,
        "observations_removed": removed,
        "observations_added": len(result["observations"]),
    }
