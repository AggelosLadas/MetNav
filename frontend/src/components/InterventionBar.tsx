import { INTERVENTION_LABELS, type InterventionId } from "../lib/types";

export function InterventionBars({
  ranked,
}: {
  ranked: { intervention: InterventionId; probability: number }[];
}) {
  const max = Math.max(...ranked.map((r) => r.probability), 0.001);
  return (
    <ul className="space-y-2">
      {ranked.map((r, idx) => {
        const pct = Math.round(r.probability * 100);
        const width = Math.max(2, (r.probability / max) * 100);
        return (
          <li key={r.intervention} className="text-sm">
            <div className="flex items-center justify-between mb-1">
              <span className="font-medium flex items-center gap-2">
                {idx === 0 && (
                  <span className="chip bg-brand-50 text-brand-700 border border-brand-200 text-[10px] uppercase tracking-wide">
                    Top
                  </span>
                )}
                {INTERVENTION_LABELS[r.intervention]}
              </span>
              <span className={idx === 0 ? "text-brand-600 font-semibold" : "text-slate-600"}>
                {pct}%
              </span>
            </div>
            <div className="h-2 rounded bg-slate-100 overflow-hidden">
              <div
                className={idx === 0 ? "h-full bg-brand-500" : "h-full bg-slate-400"}
                style={{ width: `${width}%` }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}
