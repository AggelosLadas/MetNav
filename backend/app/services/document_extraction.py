"""LLM-driven document → observations extraction.

Strategy:
- PDFs: extract text per page (pypdf), then ask the LLM to map text into
  the 10-category observation schema as JSON.
- Images: pass directly as a vision content part.

The contract returned by the model is::

    {
      "summary": "...",
      "observations": [
        {"category": "glycemic", "observed_on": "YYYY-MM-DD",
         "source": "document", "confidence": 0..1,
         "metrics": {<per-category fields>}}
      ]
    }

We validate each observation against its per-category Pydantic model;
malformed entries are dropped with a logged warning rather than failing
the whole upload.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path

from pypdf import PdfReader

from app.models.observations import ObservationCategory
from app.schemas.observations import category_metric_model
from app.services.llm_provider import (
    ChatMessage,
    encode_image_for_vision,
    get_provider,
)

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a clinical data extraction assistant. \
Given a document (lab report, CGM export, food diary, wearable summary, \
biochemistry panel, lipid panel, hepatic panel, renal panel, genotyping \
report, microbiome report, etc.), extract structured observations and return \
STRICT JSON matching this schema:

{
  "summary": str,
  "observations": [
    {
      "category": one of [glycemic, nutrition, activity, sleep, stress_mh, vitals,
                          body_composition, adherence, gut, environmental,
                          lipids, liver, renal, genomic, microbiome],
      "observed_on": "YYYY-MM-DD" (use the most plausible date in the document — sample/draw date if present, otherwise report date),
      "source": str (e.g. "lab", "cgm", "wearable", "food_diary", "document", "ngs", "microbiome"),
      "confidence": 0.0 to 1.0,
      "metrics": { /* per-category metric keys; see field list below */ }
    }
  ]
}

Important rules:
* Each observation row must belong to EXACTLY ONE category. If a lab
  report contains lipids, liver enzymes, and renal markers, emit
  separate observations for `lipids`, `liver`, and `renal` — do not
  combine them under `vitals` or anywhere else.
* Use the metric keys exactly as listed below. Skip any you cannot
  determine. Convert to the units shown (mg/dL, U/L, etc.).
* If multiple time points are present (e.g. CGM with daily values),
  emit one observation per distinct observed_on date.

Allowed metric keys per category:
- glycemic: avg_glucose_mgdl, time_in_range_pct, glucose_cv_pct, fasting_glucose_mgdl, postprandial_peak_mgdl, hba1c_pct
- nutrition: calories_kcal, carbs_g, protein_g, fat_g, fiber_g, alcohol_units, first_meal_time, last_meal_time, eating_window_hours
- activity: steps_per_day, exercise_minutes_per_week, moderate_minutes_per_week, vigorous_minutes_per_week, sedentary_minutes_per_day, resting_heart_rate_bpm
- sleep: total_sleep_hours, deep_sleep_hours, rem_sleep_hours, awakenings_per_night, bedtime, sleep_onset_minutes, sleep_efficiency_pct
- stress_mh: perceived_stress_0_10, mood_0_10, hrv_ms, mindfulness_minutes, phq9, gad7
- vitals: heart_rate_bpm, systolic_mmhg, diastolic_mmhg, spo2_pct, body_temperature_c
- body_composition: weight_kg, bmi, body_fat_pct, waist_cm, visceral_fat_index, muscle_mass_kg
- adherence: medication_name, taken, dose, intended_dose_time, actual_dose_time, side_effects, refill_due_date
- gut: bowel_frequency_per_day, bristol_scale, bloating_0_10, nausea_0_10, abdominal_pain_0_10, other_symptoms
- environmental: shift_work, travel_timezones_crossed, screen_time_hours, sunlight_minutes, smoking_status, living_situation
- lipids: total_cholesterol_mgdl, ldl_mgdl, hdl_mgdl, triglycerides_mgdl, non_hdl_mgdl, apob_mgdl, lpa_nmol_l
- liver: alt_u_l, ast_u_l, ggt_u_l, alp_u_l, bilirubin_mgdl, albumin_g_dl, fib4_index, nfs_score, fatty_liver_index
- renal: egfr_ml_min_173, creatinine_mgdl, urine_acr_mg_g, bun_mgdl, potassium_meq_l
- genomic: obesity_prs_z, t2d_prs_z, insulin_resistance_prs_z, beta_cell_dysfunction_prs_z, appetite_satiety_prs_z, lipid_prs_z, nafld_prs_z, waist_hip_ratio_prs_z, cv_risk_prs_z, glp1_response_class, metformin_response_class, ancestry, panel
- microbiome: shannon_alpha, simpson_alpha, observed_species, firmicutes_pct, bacteroidetes_pct, actinobacteria_pct, proteobacteria_pct, akkermansia_pct, f_prausnitzii_pct, bifidobacterium_pct, firmicutes_bacteroidetes_ratio, dysbiosis_index, scfa_production_score, bile_acid_metabolism_score, carb_fermentation_score, predicted_postprandial_glucose_auc, glycemic_response_phenotype, probiotic_responsiveness, fiber_responsiveness, sequencing_platform

Common synonyms / conversions you should normalize:
- "Glycated haemoglobin" / "HbA1c" / "A1C" → hba1c_pct (in %)
- "Total cholesterol" / "Chol" → total_cholesterol_mgdl
- "Low-density lipoprotein" → ldl_mgdl
- "High-density lipoprotein" → hdl_mgdl
- "Trigs" / "TG" → triglycerides_mgdl
- "SGPT" / "ALT" → alt_u_l
- "SGOT" / "AST" → ast_u_l
- "Gamma-GT" / "GGT" → ggt_u_l
- "Estimated GFR" / "eGFR" → egfr_ml_min_173
- "Albumin/Creatinine ratio" / "UACR" → urine_acr_mg_g
- mmol/L glucose → multiply by 18 for mg/dL
- mmol/L cholesterol/LDL/HDL → multiply by 38.67 for mg/dL
- mmol/L triglycerides → multiply by 88.57 for mg/dL

Food photos (casual meal images, NOT printed nutrition labels):
* If the image shows a meal, dish, plated food, take-out, drinks, or
  cooked food on a plate / bowl / wrapper (a burger on a tray, a salad
  bowl, a coffee cup, a slice of pizza, etc.), emit ONE `nutrition`
  observation per distinct meal you can see in the photo.
* Estimate per-meal totals from the visible items and apparent portion:
  `calories_kcal`, `carbs_g`, `protein_g`, `fat_g`, `fiber_g`, and
  `alcohol_units` if drinks are visible. Skip keys you genuinely cannot
  estimate; do NOT invent fiber if no plant matter is visible.
* Use standard portion references: a deck of cards ≈ 85g cooked meat,
  a tennis ball ≈ 1 cup of rice/pasta, a closed fist ≈ 1 cup of veg.
* Confidence for food-photo estimates should be 0.3–0.6 (visual
  estimation is imprecise). Reserve >0.6 for unambiguous packaging
  with visible nutrition labels.
* `source`: use "food_photo" for casual meal photos, "nutrition_label"
  for printed packaging panels, "food_diary" for handwritten/printed
  diaries.
* `observed_on`: use the date shown in the user message ("today is …")
  unless the image has an embedded timestamp (clock, receipt, overlay).
* `summary` should read like a one-liner the patient will see in their
  own dashboard: "Cheeseburger + fries, ~850 kcal · P 35 / C 90 / F 35 g".

Return ONLY the JSON object.
"""


def _pdf_to_text(path: Path) -> str:
    reader = PdfReader(str(path))
    chunks = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        chunks.append(f"\n\n--- page {i + 1} ---\n{text}")
    return "".join(chunks)


def _strip_json(s: str) -> str:
    # If the model wrapped JSON in a code fence, strip it
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else s


def extract_from_file(path: Path, content_type: str) -> dict:
    provider = get_provider()
    if content_type == "application/pdf" or path.suffix.lower() == ".pdf":
        text = _pdf_to_text(path)
        user_msg: list[dict] | str = (
            f"Document text follows. Extract observations.\n\n{text[:18000]}"
        )
        raw = provider.chat(
            "vision_extraction",
            [
                ChatMessage("system", EXTRACTION_SYSTEM_PROMPT),
                ChatMessage("user", user_msg),
            ],
            response_format={"type": "json_object"},
        )
    else:
        # Image path. Pass today so the model has a fallback observed_on
        # for casual food photos with no embedded timestamp.
        image_bytes = path.read_bytes()
        mime = content_type or "image/png"
        user_text = (
            f"Today is {date.today().isoformat()}. Extract observations from "
            "this image. If it's a meal photo, estimate the nutrition (per the "
            "food-photo rules in the system prompt). If it's a clinical "
            "document, lab printout, CGM screenshot, or wearable summary, "
            "extract those metrics as usual."
        )
        content = [
            {"type": "text", "text": user_text},
            encode_image_for_vision(image_bytes, mime=mime),
        ]
        raw = provider.chat(
            "vision_extraction",
            [
                ChatMessage("system", EXTRACTION_SYSTEM_PROMPT),
                ChatMessage("user", content),
            ],
            response_format={"type": "json_object"},
        )

    try:
        data = json.loads(_strip_json(raw))
    except json.JSONDecodeError as e:
        logger.warning("LLM extraction returned non-JSON: %s", e)
        return {"summary": "Extraction failed: model returned non-JSON.", "observations": []}

    cleaned_obs: list[dict] = []
    for obs in data.get("observations", []):
        try:
            cat = ObservationCategory(obs["category"])
            model = category_metric_model(cat)
            metrics = model.model_validate(obs.get("metrics", {})).model_dump(
                mode="json", exclude_none=False
            )
            # Skip observations the model emitted with no actual metric values —
            # otherwise we'd accumulate empty rows for every category the LLM
            # mentions but can't fill in.
            non_null = sum(
                1 for v in metrics.values()
                if v is not None and v != [] and v != ""
            )
            if non_null == 0:
                logger.info("Skipping empty %s observation from LLM extraction", cat.value)
                continue
            cleaned_obs.append(
                {
                    "category": cat,
                    "observed_on": date.fromisoformat(obs["observed_on"]),
                    "source": obs.get("source", "document"),
                    "confidence": float(obs.get("confidence", 0.7)),
                    "metrics": metrics,
                }
            )
        except Exception as e:
            logger.warning("Dropping malformed observation: %s (%r)", e, obs)
    return {
        "summary": str(data.get("summary", "")).strip()[:4000],
        "observations": cleaned_obs,
    }
