import type { BaselineRiskOut } from "../lib/types";

function RiskGauge({ label, value, hint }: { label: string; value: number; hint?: string }) {
  const pct = Math.round(value * 100);
  const color =
    value >= 0.5 ? "bg-rose-500" : value >= 0.25 ? "bg-amber-500" : "bg-emerald-500";
  return (
    <div className="border border-slate-100 rounded p-3">
      <div className="flex items-center justify-between mb-2">
        <span className="text-sm font-medium text-slate-700">{label}</span>
        <span className="text-sm font-semibold tabular-nums">{pct}%</span>
      </div>
      <div className="h-2 rounded bg-slate-100 overflow-hidden">
        <div className={`h-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      {hint && <div className="text-xs text-slate-400 mt-1">{hint}</div>}
    </div>
  );
}

export function RiskScores({ risk }: { risk: BaselineRiskOut }) {
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-lg">Baseline metabolic risk</h3>
        <span className="chip bg-slate-100 text-slate-600 text-xs">
          coverage {Math.round(risk.feature_coverage * 100)}%
        </span>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
        <RiskGauge label="T2D — 5 yr" value={risk.risk_t2d_5yr} hint="Incident T2D" />
        <RiskGauge label="CV — 10 yr" value={risk.risk_cv_10yr} hint="Pooled CV risk" />
        <RiskGauge label="NAFLD progression" value={risk.risk_nafld_progression} hint="Hepatic fibrosis" />
        <RiskGauge label="CKD progression" value={risk.risk_ckd_progression} hint="eGFR decline" />
        <RiskGauge label="Composite" value={risk.composite_metabolic_risk} hint="Mean of above" />
      </div>

      <div className="mt-4">
        <div className="flex items-center justify-between mb-2">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Top SHAP drivers
          </div>
          <div className="text-[10px] text-slate-400">
            <span className="chip bg-amber-50 text-amber-700 text-[9px] mr-1">imputed</span>
            = population prior (no patient data)
          </div>
        </div>
        <ul className="space-y-1">
          {risk.top_drivers.slice(0, 8).map((d) => {
            const pos = d.direction === "increase";
            return (
              <li key={d.feature} className="flex items-center justify-between text-sm">
                <span className={`${d.imputed ? "text-slate-400 italic" : "text-slate-700"}`}>
                  {d.feature.replace(/_/g, " ")}
                  {d.imputed && (
                    <span className="chip bg-amber-50 text-amber-700 text-[9px] ml-2">imputed</span>
                  )}
                </span>
                <span className="flex items-center gap-2">
                  <span className="text-xs text-slate-400 tabular-nums">{d.value}</span>
                  <span className={`tabular-nums ${d.imputed ? "text-slate-400" : pos ? "text-rose-600" : "text-emerald-600"}`}>
                    {pos ? "+" : ""}
                    {d.shap.toFixed(2)}
                  </span>
                </span>
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}
