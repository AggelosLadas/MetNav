import type { AdherenceOut } from "../lib/types";
import { MODULE2_INTERVENTION_LABELS } from "../lib/types";

function color(p: number, low_is_bad = true): string {
  if (low_is_bad) {
    return p >= 0.75 ? "text-emerald-600" : p >= 0.5 ? "text-amber-600" : "text-rose-600";
  }
  return p >= 0.5 ? "text-rose-600" : p >= 0.25 ? "text-amber-600" : "text-emerald-600";
}

export function AdherenceTable({ rows }: { rows: AdherenceOut[] }) {
  const sorted = [...rows].sort((a, b) => b.adherence_probability_90d - a.adherence_probability_90d);
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-lg">Adherence & dropout forecast</h3>
        <span className="text-xs text-slate-500">Cox PH + XGBoost · 6 mo · moderate</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500 text-xs uppercase tracking-wide">
              <th className="text-left py-2 px-2">Intervention</th>
              <th className="text-right py-2 px-2">P(adherent 90d)</th>
              <th className="text-right py-2 px-2">Dropout 180d</th>
              <th className="text-right py-2 px-2">Expected persistence</th>
              <th className="text-right py-2 px-2">Hazard ratio</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => (
              <tr key={r.intervention} className="border-b border-slate-100">
                <td className="py-2 px-2 font-medium">{MODULE2_INTERVENTION_LABELS[r.intervention]}</td>
                <td className={`py-2 px-2 text-right tabular-nums font-semibold ${color(r.adherence_probability_90d)}`}>
                  {(r.adherence_probability_90d * 100).toFixed(0)}%
                </td>
                <td className={`py-2 px-2 text-right tabular-nums ${color(r.dropout_risk_180d, false)}`}>
                  {(r.dropout_risk_180d * 100).toFixed(0)}%
                </td>
                <td className="py-2 px-2 text-right tabular-nums">
                  {r.expected_persistence_months.toFixed(1)} mo
                </td>
                <td className={`py-2 px-2 text-right tabular-nums ${r.hazard_ratio > 1 ? "text-rose-600" : "text-emerald-600"}`}>
                  {r.hazard_ratio.toFixed(2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
