import type { ArchetypeId, ProfileStratification } from "../lib/types";
import { ARCHETYPE_COLORS } from "../lib/types";

const ALL_ARCHETYPES: ArchetypeId[] = ["A", "B", "C", "D", "E", "F"];

export function StratificationCard({ s }: { s: ProfileStratification }) {
  const isLowRisk = s.archetype === "F";
  // For non-low-risk patients, F isn't relevant — show just A–E.
  // For low-risk patients, show all six so the user sees the no-rules-fired
  // signal explicitly.
  const visible = isLowRisk ? ALL_ARCHETYPES : (ALL_ARCHETYPES.filter((a) => a !== "F") as ArchetypeId[]);

  return (
    <div className="card">
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h3 className="font-semibold text-lg">Profile stratification</h3>
          <p className="text-sm text-slate-500">
            {s.primary_driver} · {s.best_intervention_class}
          </p>
        </div>
        <span
          className={`chip border ${ARCHETYPE_COLORS[s.archetype]} text-base px-3 py-1`}
        >
          {s.archetype} — {s.name}
        </span>
      </div>
      <div
        className={`text-sm rounded p-3 mb-3 border ${
          isLowRisk
            ? "bg-teal-50 border-teal-100 text-teal-800"
            : "bg-brand-50 border-brand-100 text-brand-700"
        }`}
      >
        {s.clinician_message}
      </div>

      <div className={`grid gap-2 mb-3 ${visible.length === 6 ? "grid-cols-6" : "grid-cols-5"}`}>
        {visible.map((a) => {
          const score = s.scores[a] ?? 0;
          const pct = Math.round(score * 100);
          const active = a === s.archetype;
          const muted = isLowRisk && a !== "F";
          return (
            <div
              key={a}
              className={`p-2 rounded border ${
                active
                  ? ARCHETYPE_COLORS[a]
                  : muted
                  ? "border-slate-200 text-slate-400 opacity-60"
                  : "border-slate-200 text-slate-500"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold">{a}</span>
                <span className="text-xs">{pct}%</span>
              </div>
              <div className="h-1.5 mt-1 rounded bg-slate-100 overflow-hidden">
                <div
                  className={active ? "h-full bg-brand-500" : "h-full bg-slate-400"}
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {s.drivers.length > 0 ? (
        <div>
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1">
            Drivers
          </div>
          <ul className="flex flex-wrap gap-1.5">
            {s.drivers.map((d, i) => (
              <li key={i} className="chip bg-slate-100 text-slate-700 text-xs">
                {d}
              </li>
            ))}
          </ul>
        </div>
      ) : isLowRisk ? (
        <div className="text-xs text-slate-500 italic">
          None of the A–E archetype rules fired for this patient — values stay within
          population-normal ranges for glycemia, adiposity, lipids/BP, lifestyle drivers,
          and organ function.
        </div>
      ) : null}
    </div>
  );
}
