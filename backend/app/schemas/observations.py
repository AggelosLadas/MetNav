"""Per-category metric schemas.

Each category has a strongly-typed metric model. The LLM extraction layer
uses these as JSON-schema contracts so the model returns shapes that map
1:1 onto the database. Every field is optional — we accept partial
extraction (e.g. a CGM export with no HbA1c).
"""
from __future__ import annotations

from datetime import date, datetime, time
from typing import Type

from pydantic import BaseModel, ConfigDict, Field

from app.models.observations import ObservationCategory


# --- 10 categories -----------------------------------------------------------

class GlycemicMetrics(BaseModel):
    """Source: CGM / fingerstick."""
    avg_glucose_mgdl: float | None = Field(default=None, description="14-day mean sensor glucose (mg/dL)")
    time_in_range_pct: float | None = Field(default=None, ge=0, le=100, description="TIR 70-180 mg/dL")
    glucose_cv_pct: float | None = Field(default=None, ge=0, le=200, description="Glycemic CV%")
    fasting_glucose_mgdl: float | None = None
    postprandial_peak_mgdl: float | None = None
    hba1c_pct: float | None = Field(default=None, ge=3, le=20)


class NutritionMetrics(BaseModel):
    """Source: food diary / app."""
    calories_kcal: float | None = None
    carbs_g: float | None = None
    protein_g: float | None = None
    fat_g: float | None = None
    fiber_g: float | None = None
    alcohol_units: float | None = None
    first_meal_time: time | None = None
    last_meal_time: time | None = None
    eating_window_hours: float | None = None


class ActivityMetrics(BaseModel):
    """Source: wearable."""
    steps_per_day: float | None = None
    exercise_minutes_per_week: float | None = None
    moderate_minutes_per_week: float | None = None
    vigorous_minutes_per_week: float | None = None
    sedentary_minutes_per_day: float | None = None
    resting_heart_rate_bpm: float | None = None


class SleepMetrics(BaseModel):
    """Source: wearable."""
    total_sleep_hours: float | None = None
    deep_sleep_hours: float | None = None
    rem_sleep_hours: float | None = None
    awakenings_per_night: float | None = None
    bedtime: time | None = None
    sleep_onset_minutes: float | None = None
    sleep_efficiency_pct: float | None = Field(default=None, ge=0, le=100)


class StressMentalHealthMetrics(BaseModel):
    """Source: wearable HRV + self-report."""
    perceived_stress_0_10: float | None = Field(default=None, ge=0, le=10)
    mood_0_10: float | None = Field(default=None, ge=0, le=10)
    hrv_ms: float | None = None
    mindfulness_minutes: float | None = None
    phq9: int | None = Field(default=None, ge=0, le=27)
    gad7: int | None = Field(default=None, ge=0, le=21)


class VitalsMetrics(BaseModel):
    """Source: wearable / BP cuff."""
    heart_rate_bpm: float | None = None
    systolic_mmhg: float | None = None
    diastolic_mmhg: float | None = None
    spo2_pct: float | None = Field(default=None, ge=70, le=100)
    body_temperature_c: float | None = None


class BodyCompositionMetrics(BaseModel):
    """Source: scale / tape."""
    weight_kg: float | None = Field(default=None, gt=20, lt=400)
    bmi: float | None = None
    body_fat_pct: float | None = Field(default=None, ge=2, le=70)
    waist_cm: float | None = None
    visceral_fat_index: float | None = None
    muscle_mass_kg: float | None = None


class AdherenceMetrics(BaseModel):
    """Source: self-report."""
    medication_name: str | None = None
    taken: bool | None = None
    dose: str | None = None
    intended_dose_time: time | None = None
    actual_dose_time: time | None = None
    side_effects: list[str] = Field(default_factory=list)
    refill_due_date: date | None = None


class GutMetrics(BaseModel):
    """Source: self-report."""
    bowel_frequency_per_day: float | None = None
    bristol_scale: int | None = Field(default=None, ge=1, le=7)
    bloating_0_10: float | None = Field(default=None, ge=0, le=10)
    nausea_0_10: float | None = Field(default=None, ge=0, le=10)
    abdominal_pain_0_10: float | None = Field(default=None, ge=0, le=10)
    other_symptoms: list[str] = Field(default_factory=list)


class EnvironmentalMetrics(BaseModel):
    """Source: self-report."""
    shift_work: bool | None = None
    travel_timezones_crossed: int | None = None
    screen_time_hours: float | None = None
    sunlight_minutes: float | None = None
    smoking_status: str | None = None  # never / former / current
    living_situation: str | None = None


class LipidsMetrics(BaseModel):
    """Source: fasting lipid panel."""
    total_cholesterol_mgdl: float | None = None
    ldl_mgdl: float | None = None
    hdl_mgdl: float | None = None
    triglycerides_mgdl: float | None = None
    non_hdl_mgdl: float | None = None
    apob_mgdl: float | None = None
    lpa_nmol_l: float | None = None


class LiverMetrics(BaseModel):
    """Source: hepatic panel (ALT/AST + derived risk indices)."""
    alt_u_l: float | None = None
    ast_u_l: float | None = None
    ggt_u_l: float | None = None
    alp_u_l: float | None = None
    bilirubin_mgdl: float | None = None
    albumin_g_dl: float | None = None
    fib4_index: float | None = None
    nfs_score: float | None = None  # NAFLD fibrosis score
    fatty_liver_index: float | None = None


class RenalMetrics(BaseModel):
    """Source: kidney panel."""
    egfr_ml_min_173: float | None = None
    creatinine_mgdl: float | None = None
    urine_acr_mg_g: float | None = None  # albumin-to-creatinine ratio
    bun_mgdl: float | None = None
    potassium_meq_l: float | None = None


class GenomicMetrics(BaseModel):
    """Polygenic risk scores derived from genotyping / WGS.

    All PRS values are z-scored to the reference population (mean 0, SD 1)
    so higher = higher inherited liability. Pharmacogenomic flags use a
    simple categorical scheme.
    """
    # Risk-trait PRS (z-score units)
    obesity_prs_z: float | None = None
    t2d_prs_z: float | None = None
    insulin_resistance_prs_z: float | None = None
    beta_cell_dysfunction_prs_z: float | None = None
    appetite_satiety_prs_z: float | None = None
    lipid_prs_z: float | None = None
    nafld_prs_z: float | None = None
    waist_hip_ratio_prs_z: float | None = None
    cv_risk_prs_z: float | None = None

    # Pharmacogenomic flags (categorical): normal / intermediate / poor / rapid
    glp1_response_class: str | None = None
    metformin_response_class: str | None = None

    # Metadata
    ancestry: str | None = None
    panel: str | None = None  # e.g. "GSA-v3", "WGS-30x"


class PharmacogenomicsMetrics(BaseModel):
    """Per-gene pharmacogenomic finding (one observation per gene).

    Fields are intentionally flexible — different genes report different
    levels of detail. Star-allele genes (CYP2C9, CYP2C19, SLCO1B1) get
    ``diplotype`` + ``phenotype`` + ``activity_score`` set; single-SNP
    risk genes (TCF7L2, KCNJ11, PPARG, GLP1R, SLC22A1, SLC47A1, ABCC8)
    get ``genotype`` + ``phenotype``.
    """
    gene: str | None = None
    diplotype: str | None = None  # e.g. "*1/*2"
    genotype: str | None = None   # e.g. "CT"
    phenotype: str | None = None  # e.g. "Intermediate Metabolizer"
    activity_score: float | None = None
    risk_allele: str | None = None
    risk_allele_count: int | None = Field(default=None, ge=0, le=2)
    trait: str | None = None
    drug_implications: list[str] = Field(default_factory=list)
    affected_drugs: list[str] = Field(default_factory=list)
    rsid: str | None = None
    chrom: str | None = None
    position: int | None = None
    source: str | None = None  # "pharmcat" | "snp-lookup"
    interpretation: str | None = None


class MicrobiomeMetrics(BaseModel):
    """16S or shotgun-derived gut microbiome features."""
    # Diversity
    shannon_alpha: float | None = None
    simpson_alpha: float | None = None
    observed_species: int | None = None

    # Composition (relative abundance, 0..1)
    firmicutes_pct: float | None = None
    bacteroidetes_pct: float | None = None
    actinobacteria_pct: float | None = None
    proteobacteria_pct: float | None = None
    akkermansia_pct: float | None = None
    f_prausnitzii_pct: float | None = None
    bifidobacterium_pct: float | None = None

    # Derived ratios + indices
    firmicutes_bacteroidetes_ratio: float | None = None
    dysbiosis_index: float | None = Field(default=None, description="Higher = more dysbiotic")
    scfa_production_score: float | None = Field(default=None, description="SCFA biosynthesis potential")
    bile_acid_metabolism_score: float | None = None
    carb_fermentation_score: float | None = None

    # Personalized response signatures
    predicted_postprandial_glucose_auc: float | None = None
    glycemic_response_phenotype: str | None = None  # low / moderate / high responder
    probiotic_responsiveness: str | None = None
    fiber_responsiveness: str | None = None

    sequencing_platform: str | None = None  # 16S-V3V4 / shotgun


_REGISTRY: dict[ObservationCategory, Type[BaseModel]] = {
    ObservationCategory.glycemic: GlycemicMetrics,
    ObservationCategory.nutrition: NutritionMetrics,
    ObservationCategory.activity: ActivityMetrics,
    ObservationCategory.sleep: SleepMetrics,
    ObservationCategory.stress_mh: StressMentalHealthMetrics,
    ObservationCategory.vitals: VitalsMetrics,
    ObservationCategory.body_composition: BodyCompositionMetrics,
    ObservationCategory.adherence: AdherenceMetrics,
    ObservationCategory.gut: GutMetrics,
    ObservationCategory.environmental: EnvironmentalMetrics,
    ObservationCategory.lipids: LipidsMetrics,
    ObservationCategory.liver: LiverMetrics,
    ObservationCategory.renal: RenalMetrics,
    ObservationCategory.genomic: GenomicMetrics,
    ObservationCategory.microbiome: MicrobiomeMetrics,
    ObservationCategory.pharmacogenomics: PharmacogenomicsMetrics,
}


def category_metric_model(category: ObservationCategory) -> Type[BaseModel]:
    """Return the Pydantic model class for a given category."""
    return _REGISTRY[category]


# --- Observation envelope ---------------------------------------------------

class ObservationCreate(BaseModel):
    category: ObservationCategory
    observed_on: date
    source: str = "manual"
    confidence: float = Field(default=1.0, ge=0, le=1)
    metrics: dict = Field(default_factory=dict)

    def validated_metrics(self) -> dict:
        """Run the metrics through the per-category schema."""
        model = category_metric_model(self.category)
        return model.model_validate(self.metrics).model_dump(mode="json", exclude_none=False)


class ObservationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    category: ObservationCategory
    observed_on: date
    source: str
    confidence: float
    metrics: dict
    document_id: int | None
    created_at: datetime
