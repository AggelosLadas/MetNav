import type { MatchedStudyBrief } from "../lib/types";

function fitColor(score: number): string {
  if (score >= 0.7) return "bg-emerald-50 text-emerald-700 border border-emerald-200";
  if (score >= 0.4) return "bg-amber-50 text-amber-700 border border-amber-200";
  return "bg-slate-100 text-slate-600 border border-slate-200";
}

export function MatchedStudiesPanel({ matches }: { matches: MatchedStudyBrief[] }) {
  if (!matches || matches.length === 0) {
    return (
      <div className="card">
        <h3 className="font-semibold mb-1">Patient-matched studies</h3>
        <p className="text-sm text-slate-500">
          Upload clinical studies on the <span className="font-mono">/studies</span> page — they
          will be matched to this patient's profile (BMI / HbA1c / age + BioBERT similarity)
          at recommendation time.
        </p>
      </div>
    );
  }

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-lg">Patient-matched studies</h3>
        <span className="text-xs text-slate-500">
          {matches.length} match{matches.length === 1 ? "" : "es"} from the study corpus
        </span>
      </div>
      <ul className="space-y-3">
        {matches.map((m) => (
          <li key={m.study_id} className="border border-slate-100 rounded p-3">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="font-medium text-sm">{m.title}</div>
                <div className="text-xs text-slate-500">
                  {[m.authors, m.journal, m.year && String(m.year)].filter(Boolean).join(" · ")}
                </div>
              </div>
              <span className={`chip text-xs ${fitColor(m.fit_score)}`}>
                {Math.round(m.fit_score * 100)}% fit
              </span>
            </div>
            {m.intervention_class && (
              <div className="mt-2">
                <span className="chip bg-brand-50 text-brand-700 text-xs">
                  {m.intervention_class}
                </span>
              </div>
            )}
            {m.population_summary && (
              <p className="text-xs text-slate-600 mt-2 line-clamp-2">{m.population_summary}</p>
            )}
            {m.primary_outcome && (
              <p className="text-xs text-slate-700 mt-1">
                <span className="font-medium uppercase tracking-wide text-slate-500 text-[10px]">
                  Outcome
                </span>{" "}
                {m.primary_outcome}
              </p>
            )}
            {m.fit_explanation.length > 0 && (
              <ul className="text-[11px] text-slate-500 mt-2 list-disc ml-4">
                {m.fit_explanation.slice(0, 4).map((e, i) => (
                  <li key={i}>{e}</li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
