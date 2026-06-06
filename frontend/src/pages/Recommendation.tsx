import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { ExplainabilityPanel } from "../components/ExplainabilityPanel";
import { InterventionBars } from "../components/InterventionBar";
import { MatchedStudiesPanel } from "../components/MatchedStudiesPanel";
import { INTERVENTION_LABELS } from "../lib/types";

function formatAge(seconds?: number | null): string {
  if (seconds == null) return "";
  if (seconds < 60) return `${Math.round(seconds)} s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  return `${Math.round(seconds / 86400)} d ago`;
}

export function RecommendationPage() {
  const { id } = useParams();
  const patientId = Number(id);
  const qc = useQueryClient();

  const patient = useQuery({
    queryKey: ["patient", patientId],
    queryFn: () => api.getPatient(patientId),
  });

  // Quick predict (fast path, no LLM)
  const predict = useQuery({
    queryKey: ["predict", patientId],
    queryFn: () => api.predict(patientId),
  });

  // Full agent recommendation — auto-loads on mount. If the per-patient
  // cache row is fresh (fingerprint matches the patient's observations
  // + study corpus), this returns instantly. Otherwise the agent runs
  // and the result is cached.
  const rec = useQuery({
    queryKey: ["recommendation", patientId],
    queryFn: () => api.recommendation(patientId, false),
    placeholderData: keepPreviousData,
    // The page is heavy; we never want it re-firing in the background.
    refetchOnMount: false,
    staleTime: Infinity,
  });

  // Force re-run = bypass cache, then write the result back into the query.
  const rerun = useMutation({
    mutationFn: async () => api.recommendation(patientId, true),
    onSuccess: (data) => qc.setQueryData(["recommendation", patientId], data),
  });

  const top = predict.data?.ranked[0];
  const sev = rec.data?.safety[0]?.severity;
  const sevColor =
    sev === "high"
      ? "bg-red-50 text-red-700 border-red-200"
      : sev === "moderate"
      ? "bg-amber-50 text-amber-700 border-amber-200"
      : sev === "low"
      ? "bg-yellow-50 text-yellow-700 border-yellow-200"
      : "bg-emerald-50 text-emerald-700 border-emerald-200";

  const cacheBadge = rec.data ? (
    rec.data.cached ? (
      <span
        className="chip bg-emerald-50 text-emerald-700 border border-emerald-200 text-xs"
        title={`Originally generated in ${
          rec.data.generation_seconds?.toFixed(1) ?? "?"
        } s. Cached until any of this patient's observations change.`}
      >
        cached · {formatAge(rec.data.cache_age_seconds)}
      </span>
    ) : (
      <span
        className="chip bg-slate-100 text-slate-600 text-xs"
        title="Fresh run — agent executed end-to-end."
      >
        fresh · {rec.data.generation_seconds?.toFixed(1) ?? "?"} s
      </span>
    )
  ) : null;

  return (
    <div className="space-y-6">
      <header className="flex items-start justify-between gap-3">
        <div>
          <Link to={`/patients/${patientId}`} className="text-sm text-slate-500 hover:text-slate-700">
            ← Back to patient
          </Link>
          <h1 className="text-2xl font-semibold mt-1">
            Recommendation — {patient.data?.full_name ?? `Patient #${patientId}`}
          </h1>
          {cacheBadge && <div className="mt-2">{cacheBadge}</div>}
        </div>
        <div className="flex gap-2 shrink-0">
          {rec.isFetching && !rec.data && (
            <span className="text-sm text-slate-500 self-center">Running agent…</span>
          )}
          <button
            className="btn-primary"
            onClick={() => rerun.mutate()}
            disabled={rerun.isPending || rec.isFetching}
            title="Force a fresh agent run, bypassing the cache."
          >
            {rerun.isPending ? "Re-running…" : rec.data ? "Force re-run" : "Run full agent"}
          </button>
        </div>
      </header>

      {predict.isLoading && <div className="text-slate-500">Computing prediction…</div>}
      {predict.error && (
        <div className="text-red-600 text-sm">{(predict.error as Error).message}</div>
      )}

      {predict.data && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="card lg:col-span-2">
            <h3 className="font-semibold mb-1">Archetype</h3>
            <div className="text-brand-600 font-semibold">{predict.data.archetype.name}</div>
            <p className="text-sm text-slate-600 mt-1">{predict.data.archetype.description}</p>
            <div className="mt-5">
              <h4 className="font-semibold mb-2">Probability of response</h4>
              <InterventionBars ranked={predict.data.ranked} />
            </div>
          </div>
          {top && (
            <div className="card">
              <h3 className="font-semibold mb-3">Why this recommendation?</h3>
              {rec.data?.top_drivers_narrative && (
                <p className="text-sm text-slate-700 bg-brand-50 border border-brand-100 rounded p-3 mb-4 whitespace-pre-wrap">
                  {rec.data.top_drivers_narrative}
                </p>
              )}
              <ExplainabilityPanel
                contributions={predict.data.contributions[top.intervention].slice(0, 8)}
                interventionLabel={INTERVENTION_LABELS[top.intervention]}
              />
            </div>
          )}
        </div>
      )}

      {rec.error && (
        <div className="card border-red-200 bg-red-50 text-red-700 text-sm">
          {(rec.error as Error).message}
        </div>
      )}

      {rec.data && (
        <>
          {rec.data.coverage && (
            <div className="card flex items-center justify-between gap-4">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Data grounding
                </div>
                <div className="text-sm text-slate-700 mt-1">
                  This recommendation is computed from{" "}
                  <span className="font-semibold">
                    {rec.data.coverage.n_observations} observation
                    {rec.data.coverage.n_observations === 1 ? "" : "s"}
                  </span>{" "}
                  across {rec.data.coverage.categories_present.length} categories.{" "}
                  {rec.data.coverage.categories_missing.length > 0 && (
                    <span className="text-amber-700">
                      No data for{" "}
                      <span className="font-mono text-xs">
                        {rec.data.coverage.categories_missing.join(", ")}
                      </span>
                      .
                    </span>
                  )}
                </div>
              </div>
              <div className="text-right">
                <div className="text-2xl font-semibold text-brand-600">
                  {Math.round(rec.data.coverage.feature_coverage * 100)}%
                </div>
                <div className="text-[10px] uppercase tracking-wide text-slate-400">
                  feature coverage
                </div>
              </div>
            </div>
          )}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="card lg:col-span-2">
              <h3 className="font-semibold mb-2">Clinician summary</h3>
              <p className="text-sm text-slate-700 whitespace-pre-wrap">
                {rec.data.clinician_analysis || rec.data.clinician_summary}
              </p>
              <div className="mt-5">
                <h4 className="font-semibold mb-2">Patient explanation</h4>
                <p className="text-sm bg-brand-50 border border-brand-100 rounded p-3 whitespace-pre-wrap">
                  {rec.data.patient_explanation}
                </p>
              </div>
            </div>
            <div className={`card border ${sevColor}`}>
              <h3 className="font-semibold mb-2">Safety check</h3>
              {rec.data.safety.map((s) => (
                <div key={s.intervention} className="text-sm">
                  <div className="mb-2">
                    Severity: <span className="font-medium">{s.severity}</span>
                  </div>
                  <Block label="Drug interactions" items={s.drug_interactions} />
                  <Block label="Contraindications" items={s.contraindications} />
                  <Block label="Monitoring" items={s.monitoring} />
                </div>
              ))}
            </div>
          </div>
          <div className="card">
            <div className="flex items-baseline justify-between mb-2">
              <h3 className="font-semibold">Evidence (guideline RAG)</h3>
              <span
                className="text-[10px] text-slate-400 uppercase tracking-wide"
                title="Relevance = cosine similarity between the query embedding and each guideline snippet, mapped to 0–100%. Snippets below 25% are hidden."
              >
                relevance ≥ 25%
              </span>
            </div>
            {(() => {
              // Filter low-relevance + dedupe by title (backend already
              // dedupes by (source,title), this also catches the case
              // where the same title appears with different sources).
              const RELEVANCE_FLOOR = 0.25;
              const seen = new Set<string>();
              const filtered = (rec.data.citations ?? [])
                .filter((c) => (c.score ?? 0) >= RELEVANCE_FLOOR)
                .filter((c) => {
                  if (seen.has(c.title)) return false;
                  seen.add(c.title);
                  return true;
                })
                .sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
                .slice(0, 5);

              const totalDropped =
                (rec.data.citations ?? []).length - filtered.length;

              if (filtered.length === 0) {
                return (
                  <p className="text-sm text-slate-400">
                    {(rec.data.citations ?? []).length === 0
                      ? "No guideline matches — seed the RAG corpus to populate."
                      : "No guideline matches above the 25% relevance floor."}
                  </p>
                );
              }
              return (
                <>
                  <ul className="space-y-3">
                    {filtered.map((c, i) => {
                      const pct = Math.round((c.score ?? 0) * 100);
                      const tone =
                        pct >= 60
                          ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                          : pct >= 40
                          ? "bg-amber-50 text-amber-700 border-amber-200"
                          : "bg-slate-100 text-slate-600 border-slate-200";
                      return (
                        <li
                          key={i}
                          className="border border-slate-100 rounded p-3"
                        >
                          <div className="flex items-center justify-between mb-1 gap-2">
                            <span className="font-medium">
                              [{c.source}] {c.title}
                            </span>
                            {c.score != null && (
                              <span
                                className={`chip border ${tone} shrink-0`}
                                title="Embedding-similarity relevance: how close this snippet sits to the query in semantic space. 0% = unrelated, 100% = exact match."
                              >
                                relevance {pct}%
                              </span>
                            )}
                          </div>
                          <p className="text-sm text-slate-600">{c.snippet}</p>
                        </li>
                      );
                    })}
                  </ul>
                  {totalDropped > 0 && (
                    <p className="text-[10px] text-slate-400 mt-3">
                      {totalDropped} lower-relevance citation
                      {totalDropped === 1 ? "" : "s"} hidden. Matched clinical
                      studies are listed separately below.
                    </p>
                  )}
                </>
              );
            })()}
          </div>
          <MatchedStudiesPanel matches={rec.data.matched_studies ?? []} />
        </>
      )}
    </div>
  );
}

function Block({ label, items }: { label: string; items: string[] }) {
  if (!items.length) return null;
  return (
    <div className="mt-2">
      <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</div>
      <ul className="list-disc ml-4 text-sm mt-1">
        {items.map((it, i) => (
          <li key={i}>{it}</li>
        ))}
      </ul>
    </div>
  );
}
