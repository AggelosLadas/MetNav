import type { Observation, ObservationCategory } from "../lib/types";
import { CATEGORY_LABELS } from "../lib/types";

function byDateDesc(a: Observation, b: Observation) {
  return b.observed_on.localeCompare(a.observed_on);
}

function formatMetric(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? `${v}` : v.toFixed(1);
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (Array.isArray(v)) return v.length ? v.join(", ") : "—";
  return String(v);
}

function ObservationRow({ obs, isLatest }: { obs: Observation; isLatest: boolean }) {
  const metrics = obs.metrics as Record<string, unknown>;
  const present = Object.entries(metrics).filter(([_, v]) => v !== null && v !== undefined);
  return (
    <div
      className={`border-l-2 pl-2 py-1 ${
        isLatest ? "border-brand-500" : "border-slate-200"
      }`}
    >
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs text-slate-500">
          {obs.observed_on}
          <span className="ml-1 text-slate-400">· {obs.source}</span>
          {obs.confidence < 0.9 && (
            <span className="ml-1 text-amber-600">· conf {obs.confidence.toFixed(2)}</span>
          )}
        </span>
        {isLatest && (
          <span className="chip bg-brand-50 text-brand-700 text-[10px] font-medium">latest</span>
        )}
      </div>
      {present.length === 0 ? (
        <div className="text-[11px] text-slate-400 italic">No structured metrics extracted.</div>
      ) : (
        <dl className="grid grid-cols-2 gap-x-3 gap-y-0.5 text-xs">
          {present.slice(0, 8).map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-slate-500 truncate">{k.replace(/_/g, " ")}</dt>
              <dd className="text-slate-800 font-medium tabular-nums">{formatMetric(v)}</dd>
            </div>
          ))}
        </dl>
      )}
      {present.length > 8 && (
        <div className="text-[10px] text-slate-400 mt-0.5">+{present.length - 8} more fields</div>
      )}
    </div>
  );
}

export function CategoryCard({
  category,
  observations,
}: {
  category: ObservationCategory;
  observations: Observation[];
}) {
  const obs = observations.filter((o) => o.category === category).sort(byDateDesc);

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-2">
        <div className="font-semibold">{CATEGORY_LABELS[category]}</div>
        <span className="chip bg-slate-100 text-slate-600 text-xs">{obs.length}</span>
      </div>
      {obs.length === 0 ? (
        <div className="text-sm text-slate-400">No observations.</div>
      ) : (
        <div
          className={`space-y-2 ${obs.length > 3 ? "max-h-72 overflow-y-auto pr-1" : ""}`}
        >
          {obs.map((o, i) => (
            <ObservationRow key={o.id} obs={o} isLatest={i === 0} />
          ))}
        </div>
      )}
    </div>
  );
}
