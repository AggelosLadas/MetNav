import type { InterventionId, ObservationCategory } from "../../lib/types";

export const PATIENT_CATEGORY_LABELS: Record<ObservationCategory, string> = {
  glycemic: "Blood sugar",
  nutrition: "Eating",
  activity: "Movement",
  sleep: "Sleep",
  stress_mh: "Mood & stress",
  vitals: "Vitals",
  body_composition: "Weight & body",
  adherence: "Sticking to your plan",
  gut: "Digestion",
  environmental: "Surroundings",
  lipids: "Cholesterol",
  liver: "Liver health",
  renal: "Kidney health",
  genomic: "Your DNA insights",
  microbiome: "Gut bacteria",
};

export const PATIENT_CATEGORY_ORDER: ObservationCategory[] = [
  "glycemic",
  "body_composition",
  "vitals",
  "activity",
  "sleep",
  "nutrition",
  "stress_mh",
  "lipids",
  "liver",
  "renal",
  "adherence",
  "gut",
  "genomic",
  "microbiome",
  "environmental",
];

export const PATIENT_INTERVENTION_LABELS: Record<InterventionId, string> = {
  lifestyle: "Lifestyle changes — diet, movement, sleep",
  pharmacotherapy_glp1: "A GLP-1 medication (e.g. semaglutide)",
  pharmacotherapy_metformin: "Metformin (a common diabetes pill)",
  combination: "Lifestyle changes combined with medication",
};

export type LikelihoodTone = "high" | "mid" | "low";

export function likelihoodBand(probability: number): {
  label: string;
  tone: LikelihoodTone;
} {
  if (probability >= 0.6) return { label: "Likely to help", tone: "high" };
  if (probability >= 0.4) return { label: "May help", tone: "mid" };
  return { label: "Less likely to help", tone: "low" };
}
