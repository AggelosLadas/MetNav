import type { Observation } from "../lib/types";

function latest(obs: Observation[]): Observation | undefined {
  if (!obs.length) return undefined;
  return [...obs].sort((a, b) => b.observed_on.localeCompare(a.observed_on))[0];
}

function getMetric(obs: Observation[], category: string, key: string): unknown {
  const filt = obs.filter((o) => o.category === category);
  const latestObs = latest(filt);
  return latestObs ? (latestObs.metrics as Record<string, unknown>)[key] : undefined;
}

function num(v: unknown): string | null {
  if (v === null || v === undefined) return null;
  if (typeof v === "number") return Number.isInteger(v) ? `${v}` : v.toFixed(1);
  return String(v);
}

/**
 * Compact strip of "marquee" numbers that anchor the patient's identity:
 * BMI · weight · waist · BP · HbA1c. Falls back gracefully when a value
 * is missing.
 */
export function HeaderMetrics({ observations }: { observations: Observation[] }) {
  const bmi = num(getMetric(observations, "body_composition", "bmi"));
  const weight = num(getMetric(observations, "body_composition", "weight_kg"));
  const waist = num(getMetric(observations, "body_composition", "waist_cm"));
  const sbp = num(getMetric(observations, "vitals", "systolic_mmhg"));
  const dbp = num(getMetric(observations, "vitals", "diastolic_mmhg"));
  const hba1c = num(getMetric(observations, "glycemic", "hba1c_pct"));
  const fpg = num(getMetric(observations, "glycemic", "fasting_glucose_mgdl"));

  const items: { label: string; value: string; tone?: string }[] = [];
  if (bmi) items.push({ label: "BMI", value: bmi });
  if (weight) items.push({ label: "Weight", value: `${weight} kg` });
  if (waist) items.push({ label: "Waist", value: `${waist} cm` });
  if (sbp && dbp) items.push({ label: "BP", value: `${sbp}/${dbp}` });
  if (hba1c) {
    const hValue = parseFloat(hba1c);
    const tone =
      hValue >= 7.0 ? "text-rose-600" : hValue >= 6.5 ? "text-amber-600" : "text-emerald-700";
    items.push({ label: "HbA1c", value: `${hba1c}%`, tone });
  }
  if (fpg) items.push({ label: "FPG", value: `${fpg}` });

  if (items.length === 0) return null;
  return (
    <div className="flex flex-wrap gap-x-5 gap-y-1 mt-2 text-sm">
      {items.map((m) => (
        <div key={m.label} className="flex items-baseline gap-1">
          <span className="text-[10px] uppercase tracking-wide text-slate-400">{m.label}</span>
          <span className={`font-semibold tabular-nums ${m.tone ?? "text-slate-800"}`}>
            {m.value}
          </span>
        </div>
      ))}
    </div>
  );
}
