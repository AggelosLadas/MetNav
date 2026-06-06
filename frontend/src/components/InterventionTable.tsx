import type { InterventionResponseOut } from "../lib/types";
import { MODULE2_INTERVENTION_LABELS } from "../lib/types";

function arrow(d: number): string {
  if (Math.abs(d) < 0.01) return "→";
  return d < 0 ? "↓" : "↑";
}

export function InterventionTable({ options }: { options: InterventionResponseOut[] }) {
  const sorted = [...options].sort((a, b) => b.overall_response_score - a.overall_response_score);
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-lg">Predicted intervention response</h3>
        <span className="text-xs text-slate-500">PyTorch multi-task NN · MC-dropout CI · 6 mo · moderate</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500 text-xs uppercase tracking-wide">
              <th className="text-left py-2 px-2">Intervention</th>
              <th className="text-right py-2 px-2">Score</th>
              <th className="text-right py-2 px-2">CATE vs LS</th>
              <th className="text-right py-2 px-2">Propensity</th>
              <th className="text-left py-2 px-2">Predicted biomarker deltas</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((opt, i) => (
              <tr key={opt.intervention} className="border-b border-slate-100">
                <td className="py-2 px-2 font-medium">
                  {i === 0 && (
                    <span className="chip bg-brand-50 text-brand-700 border border-brand-200 text-[10px] uppercase tracking-wide mr-2">
                      Top
                    </span>
                  )}
                  {MODULE2_INTERVENTION_LABELS[opt.intervention]}
                </td>
                <td className="py-2 px-2 text-right tabular-nums font-semibold">
                  {opt.overall_response_score > 0 ? "+" : ""}
                  {opt.overall_response_score.toFixed(2)}
                </td>
                <td
                  className={`py-2 px-2 text-right tabular-nums ${
                    opt.cate_uplift_vs_lifestyle > 0 ? "text-emerald-600" : "text-slate-500"
                  }`}
                >
                  {opt.cate_uplift_vs_lifestyle > 0 ? "+" : ""}
                  {opt.cate_uplift_vs_lifestyle.toFixed(2)}
                </td>
                <td className="py-2 px-2 text-right tabular-nums text-slate-500">
                  {(opt.propensity_score * 100).toFixed(0)}%
                </td>
                <td className="py-2 px-2">
                  <div className="flex flex-wrap gap-1">
                    {opt.deltas.map((d) => {
                      const imputed = !!d.baseline_imputed;
                      const klass = imputed
                        ? "chip bg-amber-50 text-amber-700 border border-amber-200 text-xs font-mono italic"
                        : "chip bg-slate-50 text-slate-700 border border-slate-200 text-xs font-mono";
                      const title = imputed
                        ? `No baseline data for ${d.biomarker}. Delta ${d.predicted_delta} reflects population priors; confidence ${d.confidence}.`
                        : `baseline ${d.baseline} ${d.units} → ${d.predicted_value} (80% CI ${d.ci_low}-${d.ci_high}), confidence ${d.confidence}`;
                      return (
                        <span key={d.biomarker} className={klass} title={title}>
                          {d.biomarker} {arrow(d.predicted_delta)}{" "}
                          {d.predicted_delta > 0 ? "+" : ""}
                          {d.predicted_delta.toFixed(2)} {d.units}
                          {imputed && (
                            <span className="ml-1 text-amber-700">(imputed)</span>
                          )}
                        </span>
                      );
                    })}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {sorted[0]?.rationale?.length > 0 && (
        <div className="mt-3 text-xs text-slate-600 bg-slate-50 border border-slate-100 rounded p-2">
          <span className="font-semibold uppercase tracking-wide text-slate-500 mr-1">Rationale ·</span>
          {sorted[0].rationale.join(" ")}
        </div>
      )}
    </div>
  );
}
