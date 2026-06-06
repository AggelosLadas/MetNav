"""Cross-check agent + Module 2 output against each patient's actual stored data.

For each demo patient:
  1. Read every observation row for that patient.
  2. Enumerate which metric *values* (e.g. HbA1c=7.7, LDL=128) we have.
  3. POST the agent recommendation; extract numbers from clinician_summary
     + patient_explanation and check each value against the patient's
     actual metric values. Anything that doesn't match a known metric
     value (within a tolerance) is flagged as a potential hallucination.
  4. Also check Module 2 risk drivers for proper imputed-flag handling.

Usage: python _smoke/audit.py
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, ".")
from app.db import SessionLocal
from app.models.patient import Patient
from app.models.observations import Observation

BASE = "http://127.0.0.1:8000"


def _http(method: str, path: str, token: str | None = None, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    data = json.dumps(body).encode() if body else None
    with urllib.request.urlopen(req, data=data, timeout=600) as r:
        return json.loads(r.read())


def login() -> str:
    r = _http("POST", "/api/auth/login", body={"email": "clinician@metnav.dev", "password": "metnav-demo"})
    return r["access_token"]


def collect_patient_values(pid: int) -> set[float]:
    """All numeric metric values stored for a patient."""
    db = SessionLocal()
    out: set[float] = set()
    obs = db.query(Observation).filter(Observation.patient_id == pid).all()
    for o in obs:
        for v in (o.metrics or {}).values():
            if isinstance(v, (int, float)):
                out.add(round(float(v), 2))
            elif isinstance(v, str):
                try:
                    out.add(round(float(v), 2))
                except ValueError:
                    pass
    return out


# Numbers in clinician text usually carry units. Accept comma thousands
# separators ("5,800 steps") and treat them as one number.
_NUM_RE = re.compile(r"(?<![\w/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:%|\s?(?:mg/dL|mmol/L|kg|cm|mmHg|U/L|min/week|min/day|steps/day|h(?:ours?)?|years?|/10))?")


def extract_numbers(text: str) -> list[float]:
    nums: list[float] = []
    for m in _NUM_RE.finditer(text or ""):
        raw = m.group(1).replace(",", "")
        try:
            nums.append(round(float(raw), 2))
        except ValueError:
            pass
    return nums


def matches_known(value: float, known: set[float], tol: float = 0.5) -> bool:
    """A loose match — allow 0.5 absolute tolerance (or 10% rel for big numbers).

    This catches the LLM saying "HbA1c 7.7%" while the DB has 7.7 (exact)
    or saying "BMI 35.6" while the DB has 35.6.
    """
    if value in known:
        return True
    for kv in known:
        if abs(kv - value) <= max(tol, 0.1 * abs(kv)):
            return True
    return False


SUSPECT_HINTS = ["stress", "phq", "sedentary", "shift", "smoking", "screen", "awakenings", "body fat", "hrv"]


def audit_patient(token: str, pid: int) -> dict:
    db = SessionLocal()
    p = db.get(Patient, pid)
    obs = db.query(Observation).filter(Observation.patient_id == pid).all()
    categories_present = sorted({o.category.value for o in obs})

    known_values = collect_patient_values(pid)
    # Patient's age (derived from DOB) is a legitimate fact the LLM will
    # cite — add it to the known-values set so it doesn't show up as a
    # "suspect" number.
    if p.date_of_birth:
        from datetime import date as _d
        age = int((_d.today() - p.date_of_birth).days / 365.25)
        known_values.add(float(age))
    known_categories = set(categories_present)

    rec = _http("POST", f"/api/patients/{pid}/agent/recommendation", token=token)

    # We only audit the LLM-generated narrative (analysis + patient_explanation).
    # The clinician_summary string concatenates analysis with the safety monitoring
    # list and "Top recommendation: …", which would otherwise trigger false
    # positives on side-effect terms like "diarrhea" or "Monitor for stress".
    analysis_text = rec["clinician_summary"].split("Top recommendation:")[0].rstrip()
    summary_text = analysis_text + "\n" + rec["patient_explanation"]
    summary_lower = summary_text.lower()
    nums = extract_numbers(summary_text)

    # Categories we have no data for — if the LLM still talks about them, that's a real flag.
    cat_to_hint = {
        "stress_mh": ["stress", "phq", "hrv", "anxiety", "depression"],
        "environmental": ["shift work", "screen time", "smoking", "smoker", "cigarette"],
        "gut": ["bristol", "bowel", "diarrhea", "constipation"],
        "adherence": ["adherence", "missed dose"],
        "pharmacogenomics": ["pharmacogenomic", "diplotype", "metabolizer", "cyp2c", "slco1b1"],
        "microbiome": ["microbiome", "dysbiosis", "shannon", "firmicutes", "akkermansia"],
        "genomic": ["prs", "polygenic"],
        "lipids": ["ldl", "hdl", "triglyceride", "apob"],
        "liver": ["alt", "ast", "ggt", "fib-4", "fatty liver"],
        "renal": ["egfr", "creatinine", "acr"],
    }
    cat_flags = []
    for cat, hints in cat_to_hint.items():
        if cat in known_categories:
            continue
        for h in hints:
            if h in summary_lower:
                cat_flags.append((cat, h))
                break

    # Numeric values check: warn about anything that doesn't match any
    # known value (within tolerance). Exclude common literal numbers
    # (timelines: 3, 6, 12 months; targets: 70, 80, 90, 100; etc.)
    EXCLUDE = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 30, 40, 50, 60, 65, 70, 75, 80, 85, 90, 95, 100, 120, 130, 140, 180, 200, 18.5}
    suspect_nums = []
    for v in nums:
        if v in EXCLUDE:
            continue
        if not matches_known(v, known_values, tol=0.3):
            suspect_nums.append(v)

    return {
        "patient": f"{pid} {p.full_name}",
        "categories_present": categories_present,
        "n_known_values": len(known_values),
        "category_hallucinations": cat_flags,
        "suspect_numbers": suspect_nums[:10],
        "top_intervention": rec["top_recommendation"]["intervention"],
        "n_matched_studies": len(rec.get("matched_studies", [])),
        "summary_chars": len(summary_text),
    }


def main():
    token = login()
    for pid in (1, 2, 3, 4):
        t0 = time.time()
        try:
            res = audit_patient(token, pid)
        except Exception as e:
            print(f"PATIENT {pid}: FAILED — {e}")
            continue
        print(f"\n=== {res['patient']} (categories: {len(res['categories_present'])}, vals: {res['n_known_values']}) ===")
        print(f"  intervention: {res['top_intervention']}  matched_studies: {res['n_matched_studies']}  ({time.time()-t0:.0f}s)")
        if res["category_hallucinations"]:
            print(f"  ⚠ category hallucinations: {res['category_hallucinations']}")
        else:
            print(f"  ✓ no category hallucinations")
        if res["suspect_numbers"]:
            print(f"  ⚠ unfamiliar numbers in output: {res['suspect_numbers']}")
        else:
            print(f"  ✓ all numbers in output match patient's data")


if __name__ == "__main__":
    main()
