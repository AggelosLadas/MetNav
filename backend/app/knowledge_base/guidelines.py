"""Hand-curated guideline snippets to seed the RAG store.

These are *paraphrased* summaries with citation pointers — replace with a
licensed/PubMed-sourced corpus for production. The point of having them
inline is to make the demo runnable offline.
"""
from app.services.rag import GuidelineDoc

DOCS: list[GuidelineDoc] = [
    GuidelineDoc(
        source="ADA",
        title="ADA Standards of Care 2024 — Pharmacotherapy for Obesity in T2D",
        text=(
            "In adults with type 2 diabetes who are overweight or obese, weight "
            "management should be a co-primary treatment goal. When weight loss "
            "is a co-primary goal, GLP-1 receptor agonists with demonstrated "
            "weight benefit (e.g. semaglutide) or dual GIP-GLP-1 agonists "
            "(tirzepatide) are preferred over agents with neutral or weight-"
            "promoting effects. Metformin remains first-line in patients where "
            "weight is not a primary concern."
        ),
    ),
    GuidelineDoc(
        source="EASD",
        title="EASD-ADA Consensus 2022 — Management of Hyperglycemia",
        text=(
            "Choice of glucose-lowering therapy should be individualized based "
            "on cardiovascular risk, weight, hypoglycemia risk, kidney function, "
            "and patient preference. In adults with established ASCVD or high "
            "CV risk, GLP-1 RAs or SGLT2 inhibitors with proven CV benefit are "
            "recommended regardless of HbA1c."
        ),
    ),
    GuidelineDoc(
        source="NICE",
        title="NICE NG28 — Type 2 Diabetes in Adults: Management (2022 update)",
        text=(
            "First-line drug treatment in T2D is metformin standard-release, "
            "titrated gradually to avoid GI side effects. If HbA1c is not "
            "controlled, consider intensification with DPP-4i, pioglitazone, or "
            "SU; in those with high CV risk, prefer SGLT2 inhibitor with proven "
            "benefit. GLP-1 RAs are recommended in triple therapy or where BMI "
            "≥35 with weight-related comorbidities."
        ),
    ),
    GuidelineDoc(
        source="NICE",
        title="NICE NG246 — Obesity: identification, assessment and management",
        text=(
            "Multicomponent lifestyle interventions (diet + physical activity + "
            "behavioural support) should be offered to all adults living with "
            "obesity. Pharmacological treatment (semaglutide, liraglutide, "
            "tirzepatide as appropriate) should be considered for adults with "
            "BMI ≥30 kg/m² (or ≥27.5 with weight-related comorbidities) when "
            "lifestyle measures have been inadequate."
        ),
    ),
    GuidelineDoc(
        source="SmPC",
        title="Semaglutide (GLP-1 RA) Summary of Product Characteristics",
        text=(
            "Contraindicated in personal or family history of medullary thyroid "
            "carcinoma or MEN2. Caution in history of pancreatitis. Common "
            "adverse effects: nausea, vomiting, diarrhea, constipation, especially "
            "during dose escalation. Renal impairment monitoring recommended if "
            "dehydration occurs from GI symptoms."
        ),
    ),
    GuidelineDoc(
        source="SmPC",
        title="Metformin SmPC — Renal and Lactic Acidosis Warnings",
        text=(
            "Contraindicated when eGFR <30 mL/min/1.73m². Dose review required "
            "when eGFR <45. Hold before iodinated contrast in patients with "
            "eGFR <60. Most common AEs are GI; persistent diarrhea may require "
            "extended-release switch or dose reduction."
        ),
    ),
    GuidelineDoc(
        source="PubMed",
        title="STEP-1 (Wilding et al., NEJM 2021) — Semaglutide 2.4mg in obesity",
        text=(
            "In adults with obesity (BMI ≥30) without diabetes, once-weekly "
            "semaglutide 2.4 mg plus lifestyle intervention produced a mean "
            "weight loss of 14.9% at week 68 vs 2.4% with placebo. Cardiometabolic "
            "risk factors improved across the cohort."
        ),
    ),
    GuidelineDoc(
        source="PubMed",
        title="SURMOUNT-1 (Jastreboff et al., NEJM 2022) — Tirzepatide in obesity",
        text=(
            "Once-weekly tirzepatide produced mean weight reduction of 15–22.5% "
            "at week 72 in adults with obesity without diabetes, alongside "
            "improvements in blood pressure, lipids, and HbA1c."
        ),
    ),
    GuidelineDoc(
        source="PubMed",
        title="DPP / DPPOS — Lifestyle vs metformin for diabetes prevention",
        text=(
            "Intensive lifestyle intervention reduced incident T2D by 58% over 3 "
            "years vs 31% for metformin in adults with prediabetes. Effect was "
            "largest in those age ≥60 and with the highest BMI."
        ),
    ),
    GuidelineDoc(
        source="WHO",
        title="WHO Cardio-metabolic Risk Assessment — Adults",
        text=(
            "Central adiposity (waist circumference, waist-to-height ratio) is a "
            "stronger predictor of metabolic risk than BMI alone. Behavioural "
            "interventions targeting sleep, activity, and dietary quality "
            "improve glycemic and lipid profiles independent of weight loss."
        ),
    ),
    GuidelineDoc(
        source="ADA",
        title="ADA — Continuous Glucose Monitoring (CGM) interpretation",
        text=(
            "Time-in-range (TIR, glucose 70–180 mg/dL) ≥70% is the recommended "
            "target for most non-pregnant adults with T2D. A 5% increase in TIR "
            "is associated with reduced microvascular complications. CV (glycemic "
            "variability) should be <36%."
        ),
    ),
    GuidelineDoc(
        source="EASD",
        title="Sleep and metabolic health (consensus 2023)",
        text=(
            "Short sleep duration (<6 hours) and irregular sleep timing are "
            "independently associated with insulin resistance, weight gain, and "
            "worse glycemic control. Behavioral sleep interventions should be "
            "considered alongside diet and activity in metabolic care plans."
        ),
    ),
]
