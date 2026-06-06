"""Seed a fifth demo patient with a full biomarker set + VCF.

Designed to exercise the PGx -> ML bridge end-to-end:
- T2D + central-adipose profile that would normally land in the
  GLP-1-candidate archetype (HbA1c 7.6, BMI 32, waist 108).
- Homozygous GLP1R Ser168/Ser168 (rs6923761 AA) -> derived
  glp1_response_class="poor", which Module 2's
  intervention_response NN treats as a -0.30 modifier on the GLP-1
  response, nudging the engine toward metformin / combination.

Idempotent on MRN. Re-running:
- Skips patient creation if MN-1005 already exists.
- Wipes its prior seed observations, prior pharmacogenomics rows, and
  prior vcf-derived genomic rows before re-writing them.

Run:
    cd backend
    python -m _smoke.seed_patient5
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

# Allow running as a script from backend/ directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.db import SessionLocal, init_db
from app.models.documents import Document, DocumentStatus
from app.models.observations import Observation, ObservationCategory
from app.models.patient import Patient
from app.models.user import User, UserRole
from app.services.genomics import (
    derive_genomic_observation_payload,
    findings_to_observation_payloads,
    process_vcf,
)


PATIENT = {
    "full_name": "Νίκος Καραγιάννης",
    "mrn": "MN-1005",
    "date_of_birth": date(1972, 3, 15),
    "sex": "M",
    "height_cm": 175,
    "notes": (
        "T2D + central adiposity, GLP-1-candidate phenotype; "
        "homozygous GLP1R Ser168/Ser168 flags reduced GLP-1 response."
    ),
}

# Observations across the categories the ML pipeline reads. One per
# category at observed_on = today, source = "seed".
OBSERVATIONS = [
    (ObservationCategory.glycemic, {
        "hba1c_pct": 7.6,
        "fasting_glucose_mgdl": 152,
        "time_in_range_pct": 58,
        "glucose_cv_pct": 38,
        "postprandial_peak_mgdl": 220,
    }),
    (ObservationCategory.body_composition, {
        "bmi": 32.0,
        "weight_kg": 98,
        "waist_cm": 108,
        "body_fat_pct": 30,
    }),
    (ObservationCategory.vitals, {
        "systolic_mmhg": 142,
        "diastolic_mmhg": 88,
        "heart_rate_bpm": 76,
    }),
    (ObservationCategory.lipids, {
        "ldl_mgdl": 138,
        "hdl_mgdl": 41,
        "triglycerides_mgdl": 178,
        "total_cholesterol_mgdl": 215,
        "apob_mgdl": 105,
    }),
    (ObservationCategory.liver, {
        "alt_u_l": 38,
        "ast_u_l": 32,
        "ggt_u_l": 45,
        "fib4_index": 1.4,
        "fatty_liver_index": 55,
    }),
    (ObservationCategory.renal, {
        "egfr_ml_min_173": 86,
        "creatinine_mgdl": 1.05,
        "urine_acr_mg_g": 14,
    }),
    (ObservationCategory.activity, {
        "steps_per_day": 4200,
        "exercise_minutes_per_week": 60,
        "sedentary_minutes_per_day": 720,
        "resting_heart_rate_bpm": 76,
    }),
    (ObservationCategory.sleep, {
        "total_sleep_hours": 6.2,
        "sleep_efficiency_pct": 80,
        "awakenings_per_night": 2,
    }),
    (ObservationCategory.stress_mh, {
        "perceived_stress_0_10": 7,
        "hrv_ms": 32,
        "phq9": 8,
    }),
    (ObservationCategory.nutrition, {
        "calories_kcal": 2500,
        "fiber_g": 16,
        "eating_window_hours": 14,
    }),
    (ObservationCategory.environmental, {
        "smoking_status": "former",
        "shift_work": False,
        "screen_time_hours": 6,
    }),
    (ObservationCategory.adherence, {
        "medication_name": "metformin 500 mg BID",
        "taken": True,
        "dose": "500 mg BID",
    }),
    (ObservationCategory.gut, {
        "bowel_frequency_per_day": 1,
        "bristol_scale": 4,
        "bloating_0_10": 3,
    }),
]


# VCF scenario:
#   rs6923761 = 2  -> GLP1R Ser/Ser, "poor" GLP-1 response  *** the lever ***
#   rs628031 = 1   -> SLC22A1 Met408 het, "intermediate" metformin
#   rs1799853 = 1  -> CYP2C9 *1/*2 Intermediate (sulfonylurea caution)
#   rs12248560 = 1 -> CYP2C19 *1/*17 Rapid (PPIs / clopidogrel)
#   rs4149056 = 0  -> SLCO1B1 *1/*1 normal (no statin issue)
VCF_SCENARIO: dict[str, int] = {
    "rs1799853": 1,
    "rs1057910": 0,
    "rs4244285": 0,
    "rs4986893": 0,
    "rs12248560": 1,
    "rs4149056": 0,
    "rs7903146": 1,
    "rs5219": 0,
    "rs1801282": 0,
    "rs6923761": 2,
    "rs628031": 1,
    "rs622342": 0,
    "rs2289669": 1,
    "rs757110": 0,
}


def _build_vcf() -> str:
    """Synthesize a minimal VCF covering every rsID in the catalog."""
    from app.ml.genomics_variants import SNP_VARIANTS, STAR_ALLELE_GENES

    rows: list[tuple[str, str, int, str, str]] = []
    for sv in SNP_VARIANTS:
        rows.append((sv.rsid, sv.chrom, sv.position, sv.ref, sv.alt))
    for gene in STAR_ALLELE_GENES.values():
        for v in gene.variants:
            rows.append((v.rsid, v.chrom, v.position, v.ref, v.alt))

    def _chrom_sort(c: str):
        try:
            return (0, int(c))
        except ValueError:
            return (1, c)

    rows.sort(key=lambda r: (_chrom_sort(r[1]), r[2]))

    header = [
        "##fileformat=VCFv4.2",
        "##reference=GRCh38",
        '##INFO=<ID=GENE,Number=1,Type=String,Description="Gene symbol">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "##source=metnav-seed-p5",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE01",
    ]
    body: list[str] = []
    gt_map = {0: "0/0", 1: "0/1", 2: "1/1"}
    seen: set[str] = set()
    for rsid, chrom, pos, ref, alt in rows:
        if rsid in seen:
            continue
        seen.add(rsid)
        n_alt = VCF_SCENARIO.get(rsid, 0)
        body.append(
            f"{chrom}\t{pos}\t{rsid}\t{ref}\t{alt}\t99\tPASS\tGENE=.\tGT\t{gt_map[n_alt]}"
        )
    return "\n".join(header + body) + "\n"


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        # 1. Patient — idempotent on MRN
        patient = db.scalar(select(Patient).where(Patient.mrn == PATIENT["mrn"]))
        clinician = db.scalar(select(User).where(User.role == UserRole.clinician))
        clinician_id = clinician.id if clinician else None
        if not patient:
            patient = Patient(**PATIENT, clinician_id=clinician_id)
            db.add(patient)
            db.commit()
            db.refresh(patient)
            print(f"[+] Created patient {patient.full_name} (id={patient.id}, MRN={patient.mrn})")
        else:
            print(f"[=] Patient {patient.mrn} already exists (id={patient.id})")

        # 2. Observations — wipe prior seed-tagged rows so this is rerunable
        removed_obs = (
            db.query(Observation)
            .filter(Observation.patient_id == patient.id, Observation.source == "seed")
            .delete()
        )
        if removed_obs:
            print(f"[~] Removed {removed_obs} prior seed observations")
        today = date.today()
        for cat, metrics in OBSERVATIONS:
            db.add(Observation(
                patient_id=patient.id,
                category=cat,
                observed_on=today,
                source="seed",
                confidence=0.95,
                metrics=metrics,
            ))
        db.commit()
        n_cats = len({c for c, _ in OBSERVATIONS})
        print(f"[+] Wrote {len(OBSERVATIONS)} observations across {n_cats} categories")

        # 3. Generate VCF and write to upload dir
        vcf_text = _build_vcf()
        vcf_dir = Path("./data/uploads") / f"patient_{patient.id}" / "genomics"
        vcf_dir.mkdir(parents=True, exist_ok=True)
        vcf_path = vcf_dir / "seed_p5.vcf"
        vcf_path.write_text(vcf_text, encoding="utf-8")
        print(f"[+] Wrote VCF to {vcf_path}")

        # Wipe prior pharmacogenomics + vcf-derived genomic rows, then
        # remove any prior Document for this VCF so the doc table stays clean.
        (
            db.query(Observation)
            .filter(
                Observation.patient_id == patient.id,
                Observation.category == ObservationCategory.pharmacogenomics,
            )
            .delete()
        )
        (
            db.query(Observation)
            .filter(
                Observation.patient_id == patient.id,
                Observation.category == ObservationCategory.genomic,
                Observation.source == "vcf-derived",
            )
            .delete()
        )
        (
            db.query(Document)
            .filter(
                Document.patient_id == patient.id,
                Document.filename == "seed_p5.vcf",
            )
            .delete()
        )
        db.commit()

        doc = Document(
            patient_id=patient.id,
            uploaded_by_id=clinician_id,
            filename="seed_p5.vcf",
            content_type="text/vcf",
            size_bytes=len(vcf_text),
            storage_path=str(vcf_path),
            status=DocumentStatus.processing,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        # 4. Run PGx pipeline
        result = process_vcf(vcf_path)
        payloads = findings_to_observation_payloads(result["findings"])
        for payload in payloads:
            db.add(Observation(patient_id=patient.id, document_id=doc.id, **payload))
        print(
            f"[+] Wrote {len(payloads)} pharmacogenomics observations "
            f"(PharmCAT used: {result['pharmcat_used']}, "
            f"{result['rsids_observed']}/{result['rsids_total']} rsIDs found)"
        )

        # 5. Bridge: PGx -> Module 2 ML response classes
        genomic_payload = derive_genomic_observation_payload(result["findings"])
        if genomic_payload:
            db.add(Observation(patient_id=patient.id, document_id=doc.id, **genomic_payload))
            print(f"[+] ML-bridge genomic observation: {genomic_payload['metrics']}")
        else:
            print("[!] No actionable PGx response classes derived")

        doc.extraction_summary = result["summary"]
        doc.status = DocumentStatus.extracted
        db.commit()

        print()
        print("=" * 60)
        print(f"Patient #{patient.id} ({patient.full_name}) ready.")
        print(f"  /patients/{patient.id}")
        print(f"  /patients/{patient.id}/recommendation")
        print(f"  /patients/{patient.id}/module2")
        print("=" * 60)
    finally:
        db.close()


if __name__ == "__main__":
    main()
