import type { FeatureContribution } from "../lib/types";

type Meta = { label: string; unit: string; explain?: string };

// Friendly names, units, and 1-line clinical context per FEATURE_SCHEMA
// key (see backend/app/ml/features.py). Anything not listed here falls
// back to the underscored key spaced out.
const FEATURE_META: Record<string, Meta> = {
  hba1c: {
    label: "HbA1c (long-term blood sugar)",
    unit: "%",
    explain: "Average blood sugar over ~3 months. Diabetic ≥ 6.5%, pre-diabetic 5.7–6.4%.",
  },
  fasting_glucose: {
    label: "Fasting glucose",
    unit: "mg/dL",
    explain: "Plasma glucose after overnight fast. Diabetic ≥ 126, impaired 100–125.",
  },
  time_in_range: {
    label: "Time in range (CGM)",
    unit: "%",
    explain: "Time with glucose 70–180 mg/dL. Target ≥ 70%.",
  },
  glucose_cv: {
    label: "Glucose variability",
    unit: "% CV",
    explain: "Coefficient of variation. Lower is steadier. Target < 36%.",
  },
  bmi: {
    label: "BMI",
    unit: "kg/m²",
    explain: "Overweight 25–29.9, obese ≥ 30, class-II obese ≥ 35.",
  },
  waist_cm: {
    label: "Waist circumference",
    unit: "cm",
    explain: "Central adiposity. Risk ≥ 102 cm (M) / ≥ 88 cm (F).",
  },
  weight_kg: { label: "Weight", unit: "kg" },
  body_fat_pct: {
    label: "Body fat",
    unit: "%",
    explain: "Typical adult range 18–28% (M), 25–38% (F); elevated above.",
  },
  steps_per_day: {
    label: "Steps",
    unit: "/day",
    explain: "Target ≥ 7,000–10,000.",
  },
  exercise_min_week: {
    label: "Moderate exercise",
    unit: "min/week",
    explain: "Target ≥ 150 min moderate or 75 min vigorous per week.",
  },
  sedentary_min: {
    label: "Sedentary time",
    unit: "min/day",
    explain: "Lower is better; > 600 min/day is associated with worse metabolic outcomes.",
  },
  sleep_hours: {
    label: "Sleep",
    unit: "h/night",
    explain: "Target 7–9 h. Short sleep impairs insulin sensitivity.",
  },
  sleep_efficiency: {
    label: "Sleep efficiency",
    unit: "%",
    explain: "Time asleep / time in bed. Target ≥ 85%.",
  },
  stress_score: {
    label: "Perceived stress",
    unit: "/10",
    explain: "Self-reported. Higher = more stress; chronic ≥ 7 is metabolically adverse.",
  },
  hrv_ms: {
    label: "HRV (resting)",
    unit: "ms",
    explain: "Heart-rate variability. Higher = better autonomic balance; typical 30–60 ms.",
  },
  systolic_bp: {
    label: "Systolic BP",
    unit: "mmHg",
    explain: "Hypertension ≥ 130 (Stage 1) or ≥ 140 (Stage 2).",
  },
  diastolic_bp: {
    label: "Diastolic BP",
    unit: "mmHg",
    explain: "Hypertension ≥ 80 (Stage 1) or ≥ 90 (Stage 2).",
  },
  fiber_g: {
    label: "Fiber intake",
    unit: "g/day",
    explain: "Target ≥ 25–30 g. Low intake (<15 g) is a metabolic risk.",
  },
  calories_kcal: {
    label: "Daily calories",
    unit: "kcal",
    explain: "Total energy intake.",
  },
  eating_window: {
    label: "Eating window",
    unit: "h/day",
    explain: "Hours between first and last meal. Shorter (8–12 h) supports metabolic health.",
  },
};

function fmtValue(v: number | null): string {
  if (v == null) return "—";
  const abs = Math.abs(v);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(0);
  return v.toFixed(1);
}

export function ExplainabilityPanel({
  contributions,
  interventionLabel,
}: {
  contributions: FeatureContribution[];
  interventionLabel?: string;
}) {
  const max = Math.max(
    ...contributions.map((c) => Math.abs(c.contribution)),
    0.001,
  );
  const target = interventionLabel ? interventionLabel : "this option";

  return (
    <div className="space-y-3">
      <p className="text-[11px] text-slate-500 leading-relaxed">
        Each row is one of this patient's values. A{" "}
        <span className="text-emerald-700 font-medium">green bar to the right</span>{" "}
        means it pushes the model <strong>toward {target}</strong>; a{" "}
        <span className="text-rose-700 font-medium">red bar to the left</span>{" "}
        means it pushes <strong>against</strong>. Bar length = strength. Hover a
        row for the clinical context.
      </p>

      <div className="flex items-center justify-between text-[10px] uppercase tracking-wide text-slate-400 px-1">
        <span>← argues against</span>
        <span>argues for →</span>
      </div>

      <div className="space-y-2">
        {contributions.map((c) => {
          const meta: Meta = FEATURE_META[c.feature] ?? {
            label: c.feature.replace(/_/g, " "),
            unit: "",
          };
          const width = (Math.abs(c.contribution) / max) * 100;
          const pos = c.direction === "increase";
          const valueStr =
            c.value != null
              ? `${fmtValue(c.value)}${meta.unit ? " " + meta.unit : ""}`
              : "";
          const tooltip = [
            meta.label + (valueStr ? `: ${valueStr}` : ""),
            meta.explain,
            `Contribution to ${target}: ${pos ? "+" : ""}${c.contribution.toFixed(2)}`,
          ]
            .filter(Boolean)
            .join("\n\n");

          return (
            <div key={c.feature} className="text-xs" title={tooltip}>
              <div className="flex justify-between mb-0.5 gap-2">
                <span className="text-slate-700 truncate flex items-baseline gap-1.5 min-w-0">
                  <span className="truncate">{meta.label}</span>
                  {valueStr && (
                    <span className="text-slate-400 text-[11px] shrink-0">
                      {valueStr}
                    </span>
                  )}
                </span>
                <span
                  className={`shrink-0 font-medium ${
                    pos ? "text-emerald-700" : "text-rose-700"
                  }`}
                >
                  {pos ? "+" : ""}
                  {c.contribution.toFixed(2)}
                </span>
              </div>
              <div className="relative h-1.5 rounded bg-slate-100 overflow-hidden flex">
                <div className="w-1/2 flex justify-end">
                  {!pos && (
                    <div
                      className="h-full bg-rose-400"
                      style={{ width: `${width}%` }}
                    />
                  )}
                </div>
                <div className="w-1/2">
                  {pos && (
                    <div
                      className="h-full bg-emerald-400"
                      style={{ width: `${width}%` }}
                    />
                  )}
                </div>
                {/* Centre line marker so the zero point is unmistakable */}
                <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300" />
              </div>
            </div>
          );
        })}
      </div>

      <p className="text-[10px] text-slate-400 leading-snug pt-2 border-t border-slate-100">
        SHAP attributions from the demo classifier — how each feature shifts
        the log-odds of {target} relative to alternatives, not the expected
        effect size on a clinical outcome.
      </p>
    </div>
  );
}
