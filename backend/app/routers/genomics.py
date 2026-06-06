"""Genomics endpoints — VCF upload + pharmacogenomic report.

POST /api/patients/{id}/genomics/vcf  — upload a .vcf or .vcf.gz file,
   run PharmCAT (if configured) + direct-SNP extraction, persist findings
   as pharmacogenomics observations, return a summary.

GET  /api/patients/{id}/genomics/report — get the latest set of
   per-gene pharmacogenomic findings for this patient, formatted for the
   PGx panel in the UI.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.deps import get_current_user, get_patient_for_user
from app.ml.genomics_variants import GENES_OF_INTEREST
from app.models.documents import Document, DocumentStatus
from app.models.observations import Observation, ObservationCategory
from app.models.user import User
from app.services import genomics
from app.services.genomics import (
    derive_genomic_observation_payload,
    findings_to_observation_payloads,
    process_vcf,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/patients/{patient_id}/genomics", tags=["genomics"])


@router.post("/vcf", status_code=status.HTTP_201_CREATED)
def upload_vcf(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    file: UploadFile = File(...),
):
    patient = get_patient_for_user(user, patient_id, db)

    name = (file.filename or "upload.vcf").lower()
    if not (name.endswith(".vcf") or name.endswith(".vcf.gz") or name.endswith(".vcf.bgz")):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="VCF must end with .vcf, .vcf.gz, or .vcf.bgz",
        )

    settings = get_settings()
    upload_dir = settings.upload_path() / f"patient_{patient.id}" / "genomics"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid4().hex}_{Path(file.filename or 'upload.vcf').name}"
    dest = upload_dir / safe_name
    data = file.file.read()
    dest.write_bytes(data)

    doc = Document(
        patient_id=patient.id,
        uploaded_by_id=user.id,
        filename=file.filename or safe_name,
        content_type=file.content_type or "text/vcf",
        size_bytes=len(data),
        storage_path=str(dest),
        status=DocumentStatus.processing,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Drop any previous pharmacogenomics observations from earlier VCFs
    # so we don't accumulate stale calls. Keep observations from other
    # categories untouched.
    removed = (
        db.query(Observation)
        .filter(
            Observation.patient_id == patient.id,
            Observation.category == ObservationCategory.pharmacogenomics,
        )
        .delete()
    )
    # Also drop previously-derived `genomic` response-class rows (source
    # tag "vcf-derived"). PRS observations from external panels stay.
    removed_derived = (
        db.query(Observation)
        .filter(
            Observation.patient_id == patient.id,
            Observation.category == ObservationCategory.genomic,
            Observation.source == "vcf-derived",
        )
        .delete()
    )

    derived_classes: dict[str, str] = {}
    try:
        result = process_vcf(dest)
        payloads = findings_to_observation_payloads(result["findings"])
        for payload in payloads:
            db.add(Observation(patient_id=patient.id, document_id=doc.id, **payload))
        # Bridge for Module 2 ML: emit a `genomic` observation with
        # response-class flags derived from the same findings, so the
        # intervention-response NN (which keys off `glp1_response_class`
        # and `metformin_response_class`) actually picks up PGx signal.
        genomic_payload = derive_genomic_observation_payload(result["findings"])
        if genomic_payload:
            derived_classes = dict(genomic_payload["metrics"])
            db.add(Observation(
                patient_id=patient.id, document_id=doc.id, **genomic_payload
            ))
        doc.extraction_summary = result["summary"]
        doc.status = DocumentStatus.extracted
        db.commit()
        db.refresh(doc)
    except Exception as e:
        doc.status = DocumentStatus.failed
        doc.error_message = str(e)[:1000]
        db.commit()
        logger.exception("VCF processing failed for patient %d", patient.id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"VCF processing failed: {e}",
        ) from e

    return {
        "document_id": doc.id,
        "status": doc.status.value,
        "summary": result["summary"],
        "pharmcat_used": result["pharmcat_used"],
        "findings_added": len(result["findings"]),
        "observations_removed": removed,
        "rsids_observed": result["rsids_observed"],
        "rsids_total": result["rsids_total"],
        "pharmcat_mode": genomics.pharmcat_mode(),
        # ML bridge: response-class flags now written to the `genomic`
        # category so Module 2 can use them. Empty dict if no actionable
        # GLP1R / SLC22A1 calls were present.
        "ml_response_classes_derived": derived_classes,
        "ml_derived_observations_removed": removed_derived,
    }


@router.get("/report")
def report(
    patient_id: int,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
):
    get_patient_for_user(user, patient_id, db)
    obs = list(
        db.scalars(
            select(Observation)
            .where(
                Observation.patient_id == patient_id,
                Observation.category == ObservationCategory.pharmacogenomics,
            )
            .order_by(Observation.observed_on.desc())
        ).all()
    )

    by_gene: dict[str, dict] = {}
    for o in obs:
        gene = (o.metrics or {}).get("gene")
        if not gene:
            continue
        # Keep the most recent finding per gene
        if gene not in by_gene:
            by_gene[gene] = {
                **(o.metrics or {}),
                "observed_on": o.observed_on.isoformat(),
                "confidence": o.confidence,
            }

    # Order: PharmCAT star-allele genes first, then single-SNP, matching
    # the canonical list the user cares about.
    findings = []
    for gene in GENES_OF_INTEREST:
        if gene in by_gene:
            findings.append(by_gene[gene])
    # Any other genes (multiple variants per gene like SLC22A1) come after.
    for gene, f in by_gene.items():
        if gene not in GENES_OF_INTEREST:
            findings.append(f)

    pharmcat_used = any(f.get("source") == "pharmcat" for f in findings)

    return {
        "patient_id": patient_id,
        "genes_of_interest": GENES_OF_INTEREST,
        "findings": findings,
        "pharmcat_used": pharmcat_used,
        "pharmcat_mode": genomics.pharmcat_mode(),
        "missing_genes": [g for g in GENES_OF_INTEREST if g not in by_gene],
    }
