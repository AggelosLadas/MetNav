import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type ChangeEvent } from "react";
import { api } from "../api/client";
import type { Study } from "../lib/types";

function StatusBadge({ s }: { s: string }) {
  const map: Record<string, string> = {
    ready: "bg-emerald-50 text-emerald-700 border border-emerald-200",
    embedding: "bg-amber-50 text-amber-700 border border-amber-200",
    chunking: "bg-amber-50 text-amber-700 border border-amber-200",
    parsing: "bg-amber-50 text-amber-700 border border-amber-200",
    uploaded: "bg-slate-100 text-slate-600",
    failed: "bg-rose-50 text-rose-700 border border-rose-200",
  };
  return <span className={`chip ${map[s] || "bg-slate-100 text-slate-600"}`}>{s}</span>;
}

function CohortChips({ s }: { s: Study }) {
  const items: string[] = [];
  if (s.intervention_class) items.push(s.intervention_class);
  if (s.cohort_size) items.push(`n=${s.cohort_size}`);
  if (s.cohort_min_age || s.cohort_max_age)
    items.push(`age ${s.cohort_min_age ?? "?"}-${s.cohort_max_age ?? "?"}`);
  if (s.cohort_min_bmi || s.cohort_max_bmi)
    items.push(`BMI ${s.cohort_min_bmi ?? "?"}-${s.cohort_max_bmi ?? "?"}`);
  if (s.cohort_min_hba1c || s.cohort_max_hba1c)
    items.push(`HbA1c ${s.cohort_min_hba1c ?? "?"}-${s.cohort_max_hba1c ?? "?"}%`);
  if (s.duration_months) items.push(`${s.duration_months} mo`);
  return (
    <div className="flex flex-wrap gap-1">
      {items.map((t, i) => (
        <span key={i} className="chip bg-slate-100 text-slate-600 text-xs">
          {t}
        </span>
      ))}
    </div>
  );
}

export function StudiesPage() {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const { data: studies, isLoading, error } = useQuery({
    queryKey: ["studies"],
    queryFn: api.listStudies,
  });

  function invalidateAll() {
    qc.invalidateQueries({ queryKey: ["studies"] });
  }

  const upload = useMutation({
    mutationFn: async (file: File) => api.uploadStudy(file),
    onSuccess: (r) =>
      setMsg(
        `Ingested "${r.title}" — ${r.chunks_indexed} chunks indexed via ${r.embedding_provider}.`
      ),
    onError: (e: Error) => setMsg(e.message),
    onSettled: () => {
      setBusy(false);
      invalidateAll();
    },
  });

  const reingest = useMutation({
    mutationFn: async (id: number) => api.reingestStudy(id),
    onSuccess: (r) => setMsg(`Re-ingested study #${r.study_id} (${r.chunks_indexed} chunks).`),
    onError: (e: Error) => setMsg(e.message),
    onSettled: invalidateAll,
  });

  const remove = useMutation({
    mutationFn: async (id: number) => api.deleteStudy(id),
    onSuccess: () => setMsg("Study removed."),
    onError: (e: Error) => setMsg(e.message),
    onSettled: invalidateAll,
  });

  function onFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    setMsg(null);
    upload.mutate(f);
    e.target.value = "";
  }

  return (
    <div className="space-y-6">
      <header className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-semibold">Clinical study corpus</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Upload clinical studies as PDF. The pipeline parses, chunks (512 tok / 64 overlap),
            extracts a structured cohort profile, embeds with BioBERT (when configured), and
            indexes into the studies vector store. Studies are matched to each patient at
            recommendation time.
          </p>
        </div>
        <label className={`btn-primary cursor-pointer ${busy ? "opacity-60" : ""}`}>
          {busy ? "Ingesting…" : "Upload PDF"}
          <input
            type="file"
            className="hidden"
            accept="application/pdf,.pdf"
            disabled={busy}
            onChange={onFile}
          />
        </label>
      </header>

      {msg && (
        <div className="text-sm rounded p-2 border border-slate-200 bg-slate-50">{msg}</div>
      )}

      {isLoading && <div className="text-slate-500">Loading studies…</div>}
      {error && <div className="text-red-600 text-sm">{(error as Error).message}</div>}

      <ul className="space-y-3">
        {studies?.map((s) => (
          <li key={s.id} className="card">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <h3 className="font-semibold text-slate-900 truncate">{s.title}</h3>
                  <StatusBadge s={s.status} />
                </div>
                <div className="text-xs text-slate-500 mt-0.5">
                  {[s.authors, s.journal, s.year && String(s.year)].filter(Boolean).join(" · ")}
                </div>
                <div className="mt-2">
                  <CohortChips s={s} />
                </div>
                {s.population_summary && (
                  <p className="text-sm text-slate-600 mt-2 line-clamp-2">{s.population_summary}</p>
                )}
                {s.primary_outcome && (
                  <p className="text-xs text-slate-500 mt-1">
                    <span className="font-medium">Primary outcome:</span> {s.primary_outcome}
                  </p>
                )}
                {s.error_message && (
                  <p className="text-xs text-rose-700 mt-1">{s.error_message}</p>
                )}
                <div className="text-[11px] text-slate-400 mt-2">
                  {s.chunk_count} chunks · {s.filename}
                </div>
              </div>
              <div className="flex flex-col items-end gap-1">
                <button
                  className="text-xs text-brand-600 hover:text-brand-700 disabled:text-slate-300"
                  disabled={reingest.isPending}
                  onClick={() => reingest.mutate(s.id)}
                >
                  {reingest.isPending && reingest.variables === s.id ? "Re-ingesting…" : "Re-ingest"}
                </button>
                <button
                  className="text-xs text-rose-600 hover:text-rose-700 disabled:text-slate-300"
                  disabled={remove.isPending}
                  onClick={() => {
                    if (confirm(`Remove "${s.title}"? This deletes its chunks and vectors.`)) {
                      remove.mutate(s.id);
                    }
                  }}
                >
                  Delete
                </button>
              </div>
            </div>
          </li>
        ))}
        {studies && studies.length === 0 && (
          <li className="text-slate-500 text-sm card">
            No studies yet — upload a PDF to seed the corpus.
          </li>
        )}
      </ul>
    </div>
  );
}
