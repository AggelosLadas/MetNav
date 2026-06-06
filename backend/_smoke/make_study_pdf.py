"""Generate three small synthetic study PDFs for the RAG smoke test."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

STUDIES = [
    {
        "title": "STEP-1: Semaglutide 2.4 mg in adults with obesity (NEJM 2021)",
        "authors": "Wilding JPH, Batterham RL, Calanna S, et al.",
        "journal": "New England Journal of Medicine",
        "year": 2021,
        "body": [
            "Abstract. In adults with obesity (BMI ≥30, or ≥27 with at least one weight-related "
            "comorbidity) without diabetes, the STEP-1 trial randomized 1,961 participants 2:1 "
            "to once-weekly semaglutide 2.4 mg or placebo plus lifestyle intervention for 68 weeks.",
            "Methods. Inclusion: age 18 years or older, BMI 30-45 kg/m^2 (or 27-45 with comorbidities), "
            "stable body weight. HbA1c was 5.7% on average at baseline; participants with diabetes "
            "were excluded. The intervention class is GLP-1 receptor agonist pharmacotherapy.",
            "Cohort baseline: mean age 46 years (range 18-75); 74% female; mean BMI 37.9 kg/m^2 "
            "(range 27-50); mean waist 113 cm.",
            "Primary outcome. Percentage change in body weight from baseline to week 68. "
            "Mean weight loss was 14.9% with semaglutide versus 2.4% with placebo (p<0.001). "
            "More participants achieved ≥5%, ≥10%, ≥15% weight loss with semaglutide.",
            "Safety. Nausea, diarrhea, vomiting and constipation were the most common adverse events. "
            "Discontinuation due to gastrointestinal events was 4.5% with semaglutide.",
            "Conclusion. Semaglutide 2.4 mg plus lifestyle intervention produced substantial, sustained "
            "weight loss in adults with obesity, supporting GLP-1 agonist pharmacotherapy as an effective "
            "treatment pathway."
        ],
    },
    {
        "title": "UKPDS 34: Metformin in overweight T2D patients (Lancet 1998)",
        "authors": "UK Prospective Diabetes Study Group",
        "journal": "The Lancet",
        "year": 1998,
        "body": [
            "Abstract. The UKPDS-34 trial compared intensive blood-glucose control with metformin "
            "to conventional treatment in 753 overweight patients with newly diagnosed type 2 diabetes.",
            "Methods. Eligibility: age 25-65, fasting plasma glucose 6.1-15 mmol/L (110-270 mg/dL), "
            "BMI >120% ideal body weight (approx BMI ≥25, mean 31). Median follow-up 10.7 years.",
            "Cohort: mean age 53 years (range 25-65); 55% male; mean BMI 31 kg/m^2 (range 25-48); "
            "mean HbA1c 7.1% at randomization.",
            "Primary outcome. Aggregate of diabetes-related endpoints. Metformin reduced any "
            "diabetes-related endpoint by 32% (p=0.002), diabetes-related death by 42% (p=0.017), "
            "and all-cause mortality by 36% (p=0.011).",
            "Conclusion. Metformin first-line is associated with reduced cardiovascular and "
            "mortality risk in overweight type 2 diabetes patients, supporting its role as standard "
            "first-line pharmacotherapy."
        ],
    },
    {
        "title": "PREDIMED: Mediterranean diet for primary CV prevention (NEJM 2018)",
        "authors": "Estruch R, Ros E, Salas-Salvado J, et al.",
        "journal": "New England Journal of Medicine",
        "year": 2018,
        "body": [
            "Abstract. PREDIMED randomized 7,447 high-cardiovascular-risk adults to one of three diets: "
            "Mediterranean diet with extra-virgin olive oil, Mediterranean diet with mixed nuts, or a "
            "control low-fat diet.",
            "Methods. Eligibility: age 55-80, with either type 2 diabetes or at least three CV risk "
            "factors (smoking, hypertension, dyslipidemia, BMI ≥25, family history). Mean follow-up "
            "4.8 years. Intervention class: Mediterranean diet (medical nutrition therapy).",
            "Cohort: mean age 67 years (range 55-80); 57% female; mean BMI 30 kg/m^2 (range 24-40); "
            "mean HbA1c 6.1% (only some had diabetes).",
            "Primary outcome. Major CV events (myocardial infarction, stroke, CV death). "
            "Mediterranean diet with olive oil reduced events by 31% (HR 0.69, 95% CI 0.53-0.91); "
            "Mediterranean diet with nuts reduced events by 28% (HR 0.72, 95% CI 0.54-0.95).",
            "Conclusion. A Mediterranean diet supplemented with extra-virgin olive oil or nuts "
            "reduced the incidence of major cardiovascular events in high-risk adults."
        ],
    },
]


def main():
    out_dir = Path("_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for i, s in enumerate(STUDIES, start=1):
        fname = out_dir / f"study_{i}.pdf"
        doc = SimpleDocTemplate(str(fname), pagesize=letter, title=s["title"])
        flow = []
        flow.append(Paragraph(s["title"], styles["Title"]))
        flow.append(Paragraph(f"{s['authors']} — {s['journal']} ({s['year']})", styles["Italic"]))
        flow.append(Spacer(1, 12))
        for para in s["body"]:
            flow.append(Paragraph(para, styles["Normal"]))
            flow.append(Spacer(1, 8))
        doc.build(flow)
        print("wrote", fname)


if __name__ == "__main__":
    main()
