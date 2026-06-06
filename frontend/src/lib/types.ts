export type UserRole = "clinician" | "patient" | "admin";

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
  patient_id: number | null;
}

export interface Patient {
  id: number;
  mrn: string | null;
  full_name: string;
  date_of_birth: string | null;
  sex: string | null;
  height_cm: number | null;
  notes: string | null;
  clinician_id: number | null;
  created_at: string;
  updated_at: string;
}

export type ObservationCategory =
  | "glycemic"
  | "nutrition"
  | "activity"
  | "sleep"
  | "stress_mh"
  | "vitals"
  | "body_composition"
  | "adherence"
  | "gut"
  | "environmental"
  | "lipids"
  | "liver"
  | "renal"
  | "genomic"
  | "microbiome";

export interface Observation {
  id: number;
  patient_id: number;
  category: ObservationCategory;
  observed_on: string;
  source: string;
  confidence: number;
  metrics: Record<string, unknown>;
  document_id: number | null;
  created_at: string;
}

export interface DocumentItem {
  id: number;
  filename: string;
  content_type: string;
  size_bytes: number;
  status: "uploaded" | "processing" | "extracted" | "failed";
  extraction_summary: string | null;
  error_message: string | null;
  created_at: string;
}

export type InterventionId =
  | "lifestyle"
  | "pharmacotherapy_glp1"
  | "pharmacotherapy_metformin"
  | "combination";

export interface FeatureContribution {
  feature: string;
  value: number | null;
  contribution: number;
  direction: "increase" | "decrease";
}

export interface InterventionPrediction {
  intervention: InterventionId;
  probability_of_response: number;
  rank: number;
  contributions: FeatureContribution[];
  rationale: string | null;
}

export interface SafetyCheck {
  intervention: InterventionId;
  drug_interactions: string[];
  contraindications: string[];
  monitoring: string[];
  severity: "none" | "low" | "moderate" | "high";
}

export interface EvidenceCitation {
  source: string;
  title: string;
  snippet: string;
  score: number | null;
}

export interface MatchedStudyBrief {
  study_id: number;
  title: string;
  authors: string | null;
  year: number | null;
  journal: string | null;
  intervention_class: string | null;
  population_summary: string | null;
  primary_outcome: string | null;
  fit_score: number;
  fit_explanation: string[];
}

export interface DataCoverage {
  feature_coverage: number;
  n_observations: number;
  categories_present: string[];
  categories_missing: string[];
}

export interface RecommendationResponse {
  patient_id: number;
  archetype: string;
  archetype_description: string;
  predictions: InterventionPrediction[];
  top_recommendation: InterventionPrediction;
  safety: SafetyCheck[];
  citations: EvidenceCitation[];
  matched_studies: MatchedStudyBrief[];
  patient_explanation: string;
  clinician_summary: string;
  clinician_analysis?: string | null;
  // Tight 2–3 sentence LLM narrative explaining the SHAP drivers behind
  // the top recommendation. Rendered above the explainability chart.
  top_drivers_narrative?: string | null;
  coverage?: DataCoverage | null;
  generated_at: string;
  cached?: boolean;
  cache_age_seconds?: number | null;
  generation_seconds?: number | null;
  fingerprint?: string | null;
}

export interface ProfileResponse {
  feature_vector: Record<string, number>;
  feature_present: Record<string, boolean>;
  feature_coverage: number;
  observation_count_by_category: Record<string, number>;
  observation_count: number;
}

export interface PredictResponse {
  archetype: { id: number; name: string; description: string };
  ranked: { intervention: InterventionId; probability: number }[];
  feature_vector: Record<string, number>;
  feature_present: Record<string, boolean>;
  contributions: Record<InterventionId, FeatureContribution[]>;
}

export const CATEGORY_LABELS: Record<ObservationCategory, string> = {
  glycemic: "Glycemic",
  nutrition: "Nutrition",
  activity: "Activity",
  sleep: "Sleep",
  stress_mh: "Stress / Mental health",
  vitals: "Vitals",
  body_composition: "Body composition",
  adherence: "Adherence",
  gut: "Gut",
  environmental: "Environmental",
  lipids: "Lipids",
  liver: "Liver",
  renal: "Renal",
  genomic: "Genomic (PRS)",
  microbiome: "Microbiome",
};

export const INTERVENTION_LABELS: Record<InterventionId, string> = {
  lifestyle: "Lifestyle",
  pharmacotherapy_glp1: "GLP-1 agonist",
  pharmacotherapy_metformin: "Metformin",
  combination: "Combination",
};

// --- Module 2 -------------------------------------------------------------

export type ArchetypeId = "A" | "B" | "C" | "D" | "E" | "F";

export interface ProfileStratification {
  archetype: ArchetypeId;
  name: string;
  primary_driver: string;
  best_intervention_class: string;
  clinician_message: string;
  scores: Record<ArchetypeId, number>;
  drivers: string[];
}

export interface TrajectoryPoint {
  months: number;
  value: number;
  lower: number;
  upper: number;
}

export interface TrajectoryOut {
  biomarker: "hba1c" | "weight_kg" | "cv_risk_10yr" | "fib4";
  units: string;
  baseline: number;
  points: TrajectoryPoint[];
}

export interface RiskAttribution {
  feature: string;
  value: number;
  shap: number;
  direction: "increase" | "decrease";
}

export interface BaselineRiskOut {
  risk_t2d_5yr: number;
  risk_cv_10yr: number;
  risk_nafld_progression: number;
  risk_ckd_progression: number;
  composite_metabolic_risk: number;
  trajectories: TrajectoryOut[];
  top_drivers: RiskAttribution[];
  feature_coverage: number;
  coverage_by_block: Record<string, number>;
}

export type Module2InterventionId =
  | "lifestyle"
  | "pharmacotherapy_metformin"
  | "pharmacotherapy_glp1"
  | "pharmacotherapy_sglt2"
  | "mediterranean_diet"
  | "behavioural_coaching"
  | "combination";

export const MODULE2_INTERVENTION_LABELS: Record<Module2InterventionId, string> = {
  lifestyle: "Lifestyle",
  pharmacotherapy_metformin: "Metformin",
  pharmacotherapy_glp1: "GLP-1 agonist",
  pharmacotherapy_sglt2: "SGLT2 inhibitor",
  mediterranean_diet: "Mediterranean diet",
  behavioural_coaching: "Behavioural coaching",
  combination: "Combination",
};

export interface BiomarkerDelta {
  biomarker: string;
  units: string;
  baseline: number;
  predicted_delta: number;
  predicted_value: number;
  ci_low: number;
  ci_high: number;
  confidence: number;
}

export interface InterventionResponseOut {
  intervention: Module2InterventionId;
  duration_months: number;
  deltas: BiomarkerDelta[];
  overall_response_score: number;
  propensity_score: number;
  cate_uplift_vs_lifestyle: number;
  rationale: string[];
}

export interface AdherenceOut {
  intervention: Module2InterventionId;
  duration_months: number;
  adherence_probability_90d: number;
  dropout_risk_180d: number;
  expected_persistence_months: number;
  hazard_ratio: number;
  top_risk_factors: RiskAttribution[];
}

export interface Module2Response {
  patient_id: number;
  profile_coverage: number;
  stratification: ProfileStratification;
  baseline_risk: BaselineRiskOut;
  intervention_options: InterventionResponseOut[];
  adherence: AdherenceOut[];
  generated_at: string;
}

// --- Studies (clinical RAG) ---------------------------------------------

export interface Study {
  id: number;
  title: string;
  authors: string | null;
  journal: string | null;
  year: number | null;
  doi: string | null;
  pmid: string | null;
  intervention_class: string | null;
  population_summary: string | null;
  cohort_size: number | null;
  cohort_min_age: number | null;
  cohort_max_age: number | null;
  cohort_min_bmi: number | null;
  cohort_max_bmi: number | null;
  cohort_min_hba1c: number | null;
  cohort_max_hba1c: number | null;
  cohort_sex: string | null;
  primary_outcome: string | null;
  duration_months: number | null;
  eligibility_keywords: string | null;
  status: string;
  error_message: string | null;
  chunk_count: number;
  filename: string;
  created_at: string;
}

export interface StudyUploadResponse {
  study_id: number;
  status: string;
  title: string;
  chunks_indexed: number;
  cohort: Record<string, any>;
  embedding_provider: string;
}

export interface RetrievedChunk {
  study_id: number;
  study_title: string;
  chunk_idx: number;
  chunk_type: string;
  page: number | null;
  section: string | null;
  text: string;
  full_content: string | null;
  score: number;
}

export interface StudyMatch {
  study_id: number;
  title: string;
  authors: string | null;
  year: number | null;
  journal: string | null;
  intervention_class: string | null;
  population_summary: string | null;
  primary_outcome: string | null;
  fit_score: number;
  fit_components: Record<string, number>;
  fit_explanation: string[];
  top_chunks: RetrievedChunk[];
}

export interface PatientMatchedStudies {
  patient_id: number;
  intervention_focus: string | null;
  matches: StudyMatch[];
  embedding_provider: string;
  generated_at: string;
}

// --- Pharmacogenomics ----------------------------------------------------

export interface PgxFinding {
  gene: string;
  diplotype?: string | null;
  genotype?: string | null;
  phenotype?: string | null;
  activity_score?: number | null;
  risk_allele?: string | null;
  risk_allele_count?: number | null;
  trait?: string | null;
  drug_implications: string[];
  affected_drugs: string[];
  rsid?: string | null;
  chrom?: string | null;
  position?: number | null;
  source?: string | null;
  interpretation?: string | null;
  observed_on?: string;
  confidence?: number;
}

export interface PgxReport {
  patient_id: number;
  genes_of_interest: string[];
  findings: PgxFinding[];
  pharmcat_used: boolean;
  pharmcat_mode: string;
  missing_genes: string[];
}

export interface VcfUploadResponse {
  document_id: number;
  status: string;
  summary: string;
  pharmcat_used: boolean;
  findings_added: number;
  observations_removed: number;
  rsids_observed: number;
  rsids_total: number;
  pharmcat_mode: string;
}

export const ARCHETYPE_COLORS: Record<ArchetypeId, string> = {
  A: "bg-amber-50 text-amber-700 border-amber-200",
  B: "bg-purple-50 text-purple-700 border-purple-200",
  C: "bg-rose-50 text-rose-700 border-rose-200",
  D: "bg-emerald-50 text-emerald-700 border-emerald-200",
  E: "bg-slate-50 text-slate-700 border-slate-300",
  F: "bg-teal-50 text-teal-700 border-teal-200",
};
