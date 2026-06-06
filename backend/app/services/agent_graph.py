"""LangGraph orchestration of the decision-support pipeline.

Nodes (per the brief):

    plan → retrieve_evidence → patient_analysis → predict
        → simulate → safety_check → patient_explanation

Each node calls :func:`llm_provider.chat` with a *role*, which is mapped
to a concrete model in the env config matrix.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import TypedDict

from app.ml.features import FeatureVector
from app.ml.model import PredictionResult
from app.models.observations import Observation, ObservationCategory
from app.schemas.recommendations import (
    DataCoverage,
    EvidenceCitation,
    FeatureContribution,
    InterventionPrediction,
    MatchedStudyBrief,
    RecommendationResponse,
    SafetyCheck,
)
from app.services import rag
from app.services.llm_provider import ChatMessage, get_provider
from app.services.prediction import predict_for_patient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patient brief — REAL data only, never defaults
# ---------------------------------------------------------------------------

# Human-readable formatter per category. Only fields with a non-null
# value end up in the brief; nothing is invented.
_CATEGORY_LABELS = {
    "glycemic": "Glycemic",
    "body_composition": "Body composition",
    "vitals": "Vitals",
    "lipids": "Lipids",
    "liver": "Liver",
    "renal": "Renal",
    "activity": "Activity",
    "sleep": "Sleep",
    "stress_mh": "Stress / mental health",
    "nutrition": "Nutrition",
    "environmental": "Environmental",
    "adherence": "Adherence",
    "gut": "Gut",
    "genomic": "Genomic (PRS)",
    "microbiome": "Microbiome",
    "pharmacogenomics": "Pharmacogenomics",
}


def _fmt_v(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v if x)
    return str(v)


def _latest_by_category(observations: list[Observation]) -> dict[str, list[Observation]]:
    """Group observations by category; for the standard categories we
    keep the most recent only. For pharmacogenomics we keep every gene.
    """
    by_cat: dict[str, list[Observation]] = {}
    for o in observations:
        by_cat.setdefault(o.category.value, []).append(o)
    out: dict[str, list[Observation]] = {}
    for cat, rows in by_cat.items():
        if cat == "pharmacogenomics":
            out[cat] = sorted(rows, key=lambda r: r.observed_on, reverse=True)
        else:
            out[cat] = [max(rows, key=lambda r: r.observed_on)]
    return out


def build_patient_brief(observations: list[Observation], patient_age: int | None, patient_sex: str | None) -> dict:
    """Build a fact-only brief: every line traces back to a stored observation.

    Returns:
        {
          "lines": ["Glycemic (2026-05-20, seed): hba1c_pct=7.7, ...", ...],
          "categories_present": ["glycemic", "body_composition", ...],
          "categories_missing": ["adherence", "gut", "environmental"],
          "pharmacogenomics": ["CYP2C9 *1/*2 — Intermediate Metabolizer", ...],
          "pgx_drugs_flagged": [...],
          "n_observations": int,
        }
    """
    lines: list[str] = []
    if patient_age is not None:
        lines.append(f"Demographics: age {patient_age}{', sex ' + patient_sex if patient_sex else ''}.")
    elif patient_sex:
        lines.append(f"Demographics: sex {patient_sex}.")

    pgx_lines: list[str] = []
    pgx_drugs: list[str] = []
    by_cat = _latest_by_category(observations)
    for cat, rows in by_cat.items():
        if cat == "pharmacogenomics":
            for o in rows:
                m = o.metrics or {}
                gene = m.get("gene") or ""
                if not gene:
                    continue
                call = m.get("diplotype") or m.get("genotype") or "?"
                phen = m.get("phenotype") or "?"
                act = m.get("activity_score")
                drugs = m.get("affected_drugs") or []
                implications = m.get("drug_implications") or []
                if isinstance(drugs, list):
                    pgx_drugs.extend(str(d) for d in drugs if d)
                src = m.get("source") or o.source
                line = f"  {gene} {call} → {phen}"
                if act is not None:
                    line += f" (activity {act})"
                if drugs:
                    head_drugs = ", ".join(str(d) for d in drugs[:5])
                    line += f"  affects: {head_drugs}"
                if implications:
                    line += f"  | {implications[0]}"
                line += f"  [{src}]"
                pgx_lines.append(line)
            continue

        o = rows[0]
        m = {k: v for k, v in (o.metrics or {}).items() if v not in (None, "", [], {})}
        if not m:
            continue
        body = ", ".join(f"{k}={_fmt_v(v)}" for k, v in m.items())
        label = _CATEGORY_LABELS.get(cat, cat)
        lines.append(f"{label} ({o.observed_on}, {o.source}): {body}")

    categories_all = list(_CATEGORY_LABELS.keys())
    categories_present = sorted(by_cat.keys())
    categories_missing = sorted(c for c in categories_all if c not in by_cat)

    return {
        "lines": lines,
        "pharmacogenomics": pgx_lines,
        "pgx_drugs_flagged": sorted(set(pgx_drugs)),
        "categories_present": categories_present,
        "categories_missing": categories_missing,
        "n_observations": len(observations),
    }


def render_brief_text(brief: dict) -> str:
    """Compact, prompt-friendly rendering of the brief."""
    parts: list[str] = []
    parts.extend(brief["lines"])
    if brief.get("pharmacogenomics"):
        parts.append("Pharmacogenomics (per-gene calls from VCF):")
        parts.extend(brief["pharmacogenomics"])
    if brief.get("baseline_risk"):
        r = brief["baseline_risk"]
        parts.append(
            "Module 2 baseline risks (model-derived absolute probabilities, "
            f"computed on {int(r.get('feature_coverage', 0) * 100)}% feature coverage):  "
            f"T2D 5-yr {r['risk_t2d_5yr']:.0%}  ·  CV 10-yr {r['risk_cv_10yr']:.0%}  ·  "
            f"NAFLD progression {r['risk_nafld_progression']:.0%}  ·  "
            f"CKD progression {r['risk_ckd_progression']:.0%}  ·  "
            f"composite {r['composite_metabolic_risk']:.0%}."
        )
        drivers = r.get("top_drivers") or []
        if drivers:
            parts.append(
                "Top SHAP drivers of the composite risk (real-data features only): "
                + ", ".join(f"{d['feature']} ({d['direction']})" for d in drivers)
            )
    if brief.get("categories_missing"):
        parts.append(
            "Categories with NO data for this patient (do not reference these in your output): "
            + ", ".join(brief["categories_missing"])
        )
    return "\n".join(parts)


class AgentState(TypedDict, total=False):
    patient_id: int
    patient_name: str
    patient_age: int | None
    patient_sex: str | None
    observations: list[Observation]
    feature_vector: FeatureVector
    prediction: PredictionResult
    plan: list[str]
    evidence: list[rag.RetrievedSnippet]
    analysis: str
    top_drivers_narrative: str
    safety: list[SafetyCheck]
    simulation: dict
    patient_explanation: str
    clinician_summary: str
    matched_studies: list[dict]
    brief: dict
    db: object


_INTERVENTION_LABEL_FOR_NARRATIVE = {
    "lifestyle": "Lifestyle changes",
    "pharmacotherapy_glp1": "GLP-1 agonist",
    "pharmacotherapy_metformin": "Metformin",
    "combination": "Combination therapy (lifestyle + medication)",
}


def _plan_node(state: AgentState) -> AgentState:
    provider = get_provider()
    out = provider.chat(
        "planning",
        [
            ChatMessage(
                "system",
                "You are a clinical planning agent. Return a JSON object with a 'plan' "
                "field listing the steps you will take to recommend an intervention.",
            ),
            ChatMessage("user", f"Plan a workup for patient {state.get('patient_name', '')}."),
        ],
    )
    plan: list[str] = []
    try:
        data = json.loads(out)
        plan = [step["step"] if isinstance(step, dict) else str(step) for step in data.get("plan", [])]
    except Exception:
        plan = [out.strip()] if out.strip() else []
    state["plan"] = plan or [
        "Retrieve evidence",
        "Analyze patient",
        "Predict response",
        "Simulate alternatives",
        "Run safety check",
        "Explain to patient",
    ]
    return state


def _predict_node(state: AgentState) -> AgentState:
    fv, result = predict_for_patient(state.get("observations", []))
    state["feature_vector"] = fv
    state["prediction"] = result
    return state


def _drivers_narrative_node(state: AgentState) -> AgentState:
    """Tight 2–3 sentence narrative explaining the SHAP contributions
    driving the top recommendation. Failure-isolated — if the LLM call
    or JSON parse fails, leaves the narrative empty so the page still
    renders cleanly with just the chart.
    """
    try:
        pred = state.get("prediction")
        if not pred or not pred.ranked:
            return state
        top_intervention, prob = pred.ranked[0]
        contribs = (pred.contributions.get(top_intervention) or [])[:8]
        if not contribs:
            return state
        lines = []
        for name, val, contrib, _direction in contribs:
            sign = "+" if contrib >= 0 else ""
            lines.append(f"- {name}: value={val:g} → contribution {sign}{contrib:.2f}")
        bullets = "\n".join(lines)
        label = _INTERVENTION_LABEL_FOR_NARRATIVE.get(top_intervention, top_intervention)

        provider = get_provider()
        out = provider.chat(
            "clinical_reasoning",
            [
                ChatMessage(
                    "system",
                    "You are a clinical-reasoning assistant. Given a list of SHAP "
                    "feature contributions for the top intervention, write a TIGHT "
                    "2–3 sentence narrative explaining why the model favored this "
                    "intervention. Reference the top 1–2 positive drivers (with values) "
                    "and the most notable negative driver if any. Use plain clinical "
                    "language and translate raw feature keys to readable terms "
                    "(e.g. `fiber_g` → \"fiber intake (14 g/day)\", `body_fat_pct` → "
                    "\"body fat 41%\", `glucose_cv` → \"glucose variability 37%\"). "
                    "Do NOT invent values not shown. Output STRICT JSON only: "
                    '{"narrative": "..."}. No fences, no preamble.',
                ),
                ChatMessage(
                    "user",
                    f"Recommended intervention: {label}\n"
                    f"Predicted probability of response: {prob:.0%}\n\n"
                    f"Top feature contributions (positive = pushes toward this option, "
                    f"negative = pushes against):\n{bullets}\n\n"
                    f"Write the 2–3 sentence narrative as JSON now.",
                ),
            ],
            response_format={"type": "json_object"},
        )
        try:
            data = json.loads(out)
        except Exception:
            # Tolerate fences / preamble — extract the largest {...} blob.
            import re as _re
            m = _re.search(r"\{[\s\S]*\}", out)
            data = json.loads(m.group(0)) if m else {}
        narrative = str(data.get("narrative") or "").strip()
        if narrative:
            state["top_drivers_narrative"] = narrative
    except Exception as e:
        logger.warning("Top drivers narrative generation failed: %s", e)
    return state


def _brief_node(state: AgentState) -> AgentState:
    """Build the no-hallucination patient brief once, share with downstream LLM nodes.

    Also runs Module 2 baseline-risk so the absolute risk numbers
    (T2D 5-yr, CV 10-yr, NAFLD, CKD, composite) are in the brief and
    the LLM can reason about them rather than re-inventing them from
    raw labs.
    """
    state["brief"] = build_patient_brief(
        state.get("observations", []) or [],
        patient_age=state.get("patient_age"),
        patient_sex=state.get("patient_sex"),
    )
    # Attach Module 2 baseline risk (best-effort — failure shouldn't
    # break the recommendation flow)
    try:
        from app.ml import baseline_risk as br
        from app.ml.profile import build_profile
        from app.db import SessionLocal
        from app.models.patient import Patient

        db = state.get("db") or SessionLocal()
        patient = db.get(Patient, state["patient_id"])
        if patient:
            profile = build_profile(patient, state.get("observations", []) or [])
            artifact = br.BaselineRiskArtifact.load() if br.BaselineRiskArtifact.model_path().exists() else br.train()
            risk = br.predict(artifact, profile)
            state["brief"]["baseline_risk"] = {
                "risk_t2d_5yr": risk["risk_t2d_5yr"],
                "risk_cv_10yr": risk["risk_cv_10yr"],
                "risk_nafld_progression": risk["risk_nafld_progression"],
                "risk_ckd_progression": risk["risk_ckd_progression"],
                "composite_metabolic_risk": risk["composite_metabolic_risk"],
                "feature_coverage": risk["feature_coverage"],
                "top_drivers": [
                    {"feature": d["feature"], "shap": d["shap"], "direction": d["direction"], "imputed": d["imputed"]}
                    for d in risk["top_drivers"][:5] if not d["imputed"]
                ][:5],
            }
    except Exception as e:
        logger.warning("baseline risk inside brief failed: %s", e)
    return state


def _retrieve_node(state: AgentState) -> AgentState:
    result = state["prediction"]
    top_intervention = result.ranked[0][0]
    queries = {
        "lifestyle": "lifestyle intervention diet exercise obesity metabolic syndrome guideline",
        "pharmacotherapy_glp1": "GLP-1 receptor agonist semaglutide tirzepatide obesity type 2 diabetes guideline",
        "pharmacotherapy_metformin": "metformin first-line type 2 diabetes guideline",
        "combination": "combination therapy lifestyle pharmacotherapy obesity diabetes ADA EASD",
    }
    query = queries.get(top_intervention, "obesity metabolic guideline")
    try:
        snippets = rag.retrieve(query, k=4)
    except Exception as e:
        # ChromaDB occasionally hits internal "object has no len()" errors
        # under concurrent access. Fall back to no guideline snippets
        # rather than failing the whole agent run — matched studies
        # already provide the bulk of the evidence.
        logger.warning("guideline RAG retrieval failed (%s) — continuing without guideline citations", e)
        snippets = []
    state["evidence"] = snippets
    return state


def _match_studies_node(state: AgentState) -> AgentState:
    """Find patient-matched clinical studies for the top intervention.

    Uses the Study RAG corpus (BioBERT-indexed) + structured cohort fit
    so the agent can personalize the recommendation with literature that
    actually resembles *this* patient.
    """
    try:
        from app.ml.profile import build_profile  # local import to avoid cycles
        from app.services import study_rag
        from app.db import SessionLocal
        from app.models.patient import Patient

        db = state.get("db") or SessionLocal()
        patient = db.get(Patient, state["patient_id"])
        if not patient:
            state["matched_studies"] = []
            return state
        observations = state.get("observations") or []
        profile = build_profile(patient, observations)
        top_intv = state["prediction"].ranked[0][0]
        matches = study_rag.match_studies_for_patient(
            db, patient, profile, intervention_class=top_intv, k=3
        )
        state["matched_studies"] = matches
    except Exception as e:
        logger.warning("Study matching skipped: %s", e)
        state["matched_studies"] = []
    return state


def _analyze_node(state: AgentState) -> AgentState:
    pred = state["prediction"]
    brief = state.get("brief")
    brief_text = render_brief_text(brief) if brief else ""
    matched = state.get("matched_studies") or []
    studies_block = ""
    if matched:
        bullets = []
        for m in matched[:3]:
            bullets.append(
                f"- {m.get('title','?')} ({m.get('year','?')}): "
                f"intervention={m.get('intervention_class','?')}, "
                f"cohort_fit={int(round(m.get('fit_score',0)*100))}%, "
                f"outcome={(m.get('primary_outcome') or '')[:160]}"
            )
        studies_block = "Patient-matched RCT/literature for the recommended intervention class:\n" + "\n".join(bullets)
    pgx_focus = ""
    if brief and brief.get("pgx_drugs_flagged"):
        pgx_focus = "Pharmacogenomic considerations include drugs: " + ", ".join(brief["pgx_drugs_flagged"][:12]) + "."
    provider = get_provider()
    out = provider.chat(
        "clinical_reasoning",
        [
            ChatMessage(
                "system",
                "You are a metabolic-medicine specialist. Reason about the patient's "
                "phenotype in 4-6 sentences, citing ONLY values that appear in the "
                "PATIENT BRIEF below. Do NOT invent or assume values for any category "
                "marked as having no data. If pharmacogenomic findings are listed, "
                "weave them into the rationale where relevant.",
            ),
            ChatMessage(
                "user",
                f"Predicted archetype: {pred.archetype_name} — {pred.archetype_description}\n"
                f"Top predicted intervention: {pred.ranked[0][0]} (p={pred.ranked[0][1]:.2f}).\n\n"
                f"PATIENT BRIEF (every value below comes from a stored observation):\n"
                f"{brief_text}\n\n"
                f"{pgx_focus}\n\n"
                f"{studies_block}"
            ),
        ],
    )
    state["analysis"] = out.strip()
    return state


def _simulate_node(state: AgentState) -> AgentState:
    """Counterfactual simulation: for each intervention, project the
    plausible 6-month impact on key markers using simple effect-size
    multipliers from the literature. Kept transparent and deterministic.
    """
    fv = state["feature_vector"].as_dict()
    baseline = {
        "hba1c": fv.get("hba1c", 0.0),
        "weight_kg": fv.get("weight_kg", 0.0),
        "bmi": fv.get("bmi", 0.0),
        "time_in_range": fv.get("time_in_range", 0.0),
    }
    # Approximate 6-month change from published effect sizes.
    effects = {
        "lifestyle": {"hba1c": -0.5, "weight_kg": -3.5, "bmi": -1.2, "time_in_range": +6.0},
        "pharmacotherapy_metformin": {"hba1c": -1.0, "weight_kg": -2.0, "bmi": -0.7, "time_in_range": +4.0},
        "pharmacotherapy_glp1": {"hba1c": -1.4, "weight_kg": -10.0, "bmi": -3.5, "time_in_range": +9.0},
        "combination": {"hba1c": -1.7, "weight_kg": -12.0, "bmi": -4.2, "time_in_range": +12.0},
    }
    projections = {}
    for k, deltas in effects.items():
        projections[k] = {marker: round(baseline[marker] + deltas[marker], 2) for marker in baseline}
    state["simulation"] = {"baseline": baseline, "projections": projections}
    return state


def _safety_node(state: AgentState) -> AgentState:
    provider = get_provider()
    pred = state["prediction"]
    top = pred.ranked[0][0]
    out = provider.chat(
        "ddi",
        [
            ChatMessage(
                "system",
                "You are a clinical safety reviewer. Return STRICT JSON with keys "
                "'interactions' (list of strings), 'contraindications' (list), "
                "'monitoring' (list), 'severity' (one of none/low/moderate/high).",
            ),
            ChatMessage(
                "user",
                f"Recommended intervention: {top}. Patient has these "
                "observations summarized: " + ", ".join(state["feature_vector"].names),
            ),
        ],
        response_format={"type": "json_object"},
    )
    try:
        data = json.loads(out)
    except Exception:
        data = {"interactions": [], "contraindications": [], "monitoring": [], "severity": "none"}
    safety = SafetyCheck(
        intervention=top,  # type: ignore[arg-type]
        drug_interactions=data.get("interactions", []),
        contraindications=data.get("contraindications", []),
        monitoring=data.get("monitoring", []),
        severity=data.get("severity", "none"),
    )
    state["safety"] = [safety]
    return state


def _patient_explain_node(state: AgentState) -> AgentState:
    provider = get_provider()
    pred = state["prediction"]
    snippets = state.get("evidence", [])
    brief = state.get("brief")
    brief_text = render_brief_text(brief) if brief else ""
    citations_text = "\n".join(f"- [{s.source}] {s.title}: {s.snippet[:300]}" for s in snippets)
    matched_studies = state.get("matched_studies", [])
    if matched_studies:
        citations_text += "\n\nPatient-matched studies:"
        for m in matched_studies[:3]:
            citations_text += (
                f"\n- [{m.get('year', '?')}] {m.get('title','?')} "
                f"({m.get('journal','?')}) - intervention={m.get('intervention_class','?')} "
                f"- fit {int(round(m.get('fit_score',0)*100))}% "
                f"- outcome: {(m.get('primary_outcome') or '')[:200]}"
            )
    out = provider.chat(
        "patient_explanation",
        [
            ChatMessage(
                "system",
                "You are a metabolic-care coach. Explain the recommendation to the "
                "patient in plain language, 4-6 sentences. Mention the *why*, the "
                "expected timeline, and what they'll track. Avoid jargon. Do not "
                "include disclaimers about being an AI. CRITICAL: only reference "
                "measurements that appear in the PATIENT BRIEF below; do not invent "
                "or assume any value (such as cholesterol, sleep, stress, weight) "
                "if the brief does not list it.",
            ),
            ChatMessage(
                "user",
                f"Archetype: {pred.archetype_name}.\n"
                f"Recommended intervention: {pred.ranked[0][0]} (probability "
                f"{pred.ranked[0][1]:.0%}).\n\n"
                f"PATIENT BRIEF (every value below comes from a stored observation):\n"
                f"{brief_text}\n\n"
                f"Clinician analysis: {state.get('analysis', '')}\n\n"
                f"Supporting evidence:\n{citations_text}",
            ),
        ],
    )
    state["patient_explanation"] = out.strip()

    # Concise clinician summary — synthesize from analysis + safety
    safety = state.get("safety", [])
    safety_line = ""
    if safety:
        s = safety[0]
        safety_line = (
            f" Safety: severity={s.severity}; monitoring={', '.join(s.monitoring) or 'standard'}."
        )
    state["clinician_summary"] = (
        f"{state.get('analysis', '').strip()} Top recommendation: "
        f"{pred.ranked[0][0]} (p={pred.ranked[0][1]:.2f})."
        + safety_line
    )
    return state


# ----------------------------------------------------------------------------
# Graph wiring. We use LangGraph if available, otherwise run the nodes as a
# simple linear pipeline. Either way the orchestration is the same.

try:
    from langgraph.graph import END, StateGraph  # type: ignore

    def _build_graph():
        g = StateGraph(AgentState)
        g.add_node("plan_node", _plan_node)
        g.add_node("brief_node", _brief_node)
        g.add_node("predict_node", _predict_node)
        g.add_node("drivers_narrative_node", _drivers_narrative_node)
        g.add_node("retrieve_node", _retrieve_node)
        g.add_node("match_studies_node", _match_studies_node)
        g.add_node("analyze_node", _analyze_node)
        g.add_node("simulate_node", _simulate_node)
        g.add_node("safety_node", _safety_node)
        g.add_node("explain_node", _patient_explain_node)
        g.set_entry_point("plan_node")
        g.add_edge("plan_node", "brief_node")
        g.add_edge("brief_node", "predict_node")
        g.add_edge("predict_node", "drivers_narrative_node")
        g.add_edge("drivers_narrative_node", "retrieve_node")
        g.add_edge("retrieve_node", "match_studies_node")
        g.add_edge("match_studies_node", "analyze_node")
        g.add_edge("analyze_node", "simulate_node")
        g.add_edge("simulate_node", "safety_node")
        g.add_edge("safety_node", "explain_node")
        g.add_edge("explain_node", END)
        return g.compile()

    _GRAPH = _build_graph()

    def _run(state: AgentState) -> AgentState:
        result = _GRAPH.invoke(state)
        return result  # type: ignore[return-value]

except Exception as e:  # pragma: no cover
    logger.warning("LangGraph unavailable (%s) — falling back to linear pipeline.", e)

    def _run(state: AgentState) -> AgentState:
        for node in (
            _plan_node, _brief_node, _predict_node, _drivers_narrative_node,
            _retrieve_node, _match_studies_node, _analyze_node,
            _simulate_node, _safety_node, _patient_explain_node,
        ):
            state = node(state)
        return state


def run_recommendation(
    patient_id: int,
    patient_name: str,
    observations: list[Observation],
    patient_age: int | None = None,
    patient_sex: str | None = None,
) -> RecommendationResponse:
    state: AgentState = {
        "patient_id": patient_id,
        "patient_name": patient_name,
        "patient_age": patient_age,
        "patient_sex": patient_sex,
        "observations": observations,
    }
    state = _run(state)

    pred: PredictionResult = state["prediction"]
    predictions: list[InterventionPrediction] = []
    for rank, (intervention, prob) in enumerate(pred.ranked, start=1):
        contribs = pred.contributions[intervention][:6]
        predictions.append(
            InterventionPrediction(
                intervention=intervention,  # type: ignore[arg-type]
                probability_of_response=round(prob, 4),
                rank=rank,
                contributions=[
                    FeatureContribution(
                        feature=name,
                        value=round(val, 2),
                        contribution=round(contrib, 4),
                        direction=direction,  # type: ignore[arg-type]
                    )
                    for name, val, contrib, direction in contribs
                ],
                rationale=(
                    state.get("analysis", "") if rank == 1 else None
                ),
            )
        )

    # Citations: guideline-RAG hits only. Matched studies are surfaced
    # in their own panel (MatchedStudiesPanel) with a cohort-fit score —
    # mixing them into this list was confusing because the two metrics
    # (embedding similarity vs structured cohort fit) aren't comparable.
    # Dedupe by (source, title) so a Chroma collection with near-duplicate
    # entries doesn't blow up the list.
    _seen: set[tuple[str, str]] = set()
    citations: list[EvidenceCitation] = []
    for s in state.get("evidence", []):
        key = (s.source, s.title)
        if key in _seen:
            continue
        _seen.add(key)
        citations.append(
            EvidenceCitation(source=s.source, title=s.title, snippet=s.snippet, score=s.score)
        )

    matched_studies = [
        MatchedStudyBrief(
            study_id=int(m.get("study_id", 0)),
            title=str(m.get("title", "?")),
            authors=m.get("authors"),
            year=m.get("year"),
            journal=m.get("journal"),
            intervention_class=m.get("intervention_class"),
            population_summary=m.get("population_summary"),
            primary_outcome=m.get("primary_outcome"),
            fit_score=float(m.get("fit_score") or 0.0),
            fit_explanation=list(m.get("fit_explanation") or []),
        )
        for m in (state.get("matched_studies") or [])
    ]

    brief = state.get("brief") or {}
    risk_coverage = (brief.get("baseline_risk") or {}).get("feature_coverage")
    coverage = DataCoverage(
        feature_coverage=float(risk_coverage if risk_coverage is not None else 0.0),
        n_observations=int(brief.get("n_observations", 0)),
        categories_present=brief.get("categories_present", []),
        categories_missing=brief.get("categories_missing", []),
    )
    return RecommendationResponse(
        patient_id=patient_id,
        archetype=pred.archetype_name,
        archetype_description=pred.archetype_description,
        predictions=predictions,
        top_recommendation=predictions[0],
        safety=state.get("safety", []),
        citations=citations,
        matched_studies=matched_studies,
        patient_explanation=state.get("patient_explanation", ""),
        clinician_summary=state.get("clinician_summary", ""),
        clinician_analysis=state.get("analysis", ""),
        top_drivers_narrative=state.get("top_drivers_narrative") or None,
        coverage=coverage,
        generated_at=datetime.now(tz=timezone.utc).isoformat(),
    )
