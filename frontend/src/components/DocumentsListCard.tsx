import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";

export function DocumentsListCard({ patientId }: { patientId: number }) {
  const qc = useQueryClient();
  const [msg, setMsg] = useState<string | null>(null);

  const { data: docs } = useQuery({
    queryKey: ["documents", patientId],
    queryFn: () => api.listDocuments(patientId),
  });

  function invalidateAll() {
    qc.invalidateQueries({ queryKey: ["observations", patientId] });
    qc.invalidateQueries({ queryKey: ["documents", patientId] });
    qc.invalidateQueries({ queryKey: ["profile", patientId] });
    qc.invalidateQueries({ queryKey: ["module2", patientId] });
  }

  const reextract = useMutation({
    mutationFn: async (id: number) => api.reextractDocument(patientId, id),
    onSuccess: (r) =>
      setMsg(
        `Re-extracted: removed ${r.observations_removed}, added ${r.observations_added} observations.`
      ),
    onError: (e: Error) => setMsg(e.message),
    onSettled: invalidateAll,
  });

  const remove = useMutation({
    mutationFn: async (id: number) => api.deleteDocument(patientId, id),
    onSuccess: () => setMsg("Document deleted."),
    onError: (e: Error) => setMsg(e.message),
    onSettled: invalidateAll,
  });

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold">Uploaded documents</h3>
        <span className="text-xs text-slate-500">
          {docs?.length ?? 0} file{(docs?.length ?? 0) === 1 ? "" : "s"}
        </span>
      </div>
      {msg && (
        <div className="text-sm rounded p-2 mb-3 border border-slate-200 bg-slate-50">
          {msg}
        </div>
      )}
      <ul className="space-y-2">
        {docs?.map((d) => (
          <li
            key={d.id}
            className="text-sm border border-slate-100 rounded p-3"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="truncate font-medium">{d.filename}</span>
              <span
                className={`chip ${
                  d.status === "extracted"
                    ? "bg-emerald-50 text-emerald-700"
                    : d.status === "failed"
                    ? "bg-red-50 text-red-700"
                    : "bg-slate-100 text-slate-600"
                }`}
              >
                {d.status}
              </span>
            </div>
            {d.extraction_summary && (
              <div className="text-slate-600 text-xs mt-1 line-clamp-2">
                {d.extraction_summary}
              </div>
            )}
            {d.error_message && (
              <div className="text-red-600 text-xs mt-1">{d.error_message}</div>
            )}
            <div className="flex items-center gap-2 mt-2">
              <button
                className="text-xs text-brand-600 hover:text-brand-700 disabled:text-slate-300"
                disabled={reextract.isPending}
                onClick={() => reextract.mutate(d.id)}
              >
                {reextract.isPending && reextract.variables === d.id
                  ? "Re-extracting…"
                  : "Re-extract"}
              </button>
              <span className="text-slate-300">·</span>
              <button
                className="text-xs text-rose-600 hover:text-rose-700 disabled:text-slate-300"
                disabled={remove.isPending}
                onClick={() => {
                  if (
                    confirm(
                      `Delete ${d.filename}? Its observations will also be removed.`
                    )
                  ) {
                    remove.mutate(d.id);
                  }
                }}
              >
                Delete
              </button>
            </div>
          </li>
        ))}
        {docs?.length === 0 && (
          <li className="text-slate-400 text-sm">
            No documents uploaded yet. Use the Documents card in the right
            sidebar to add one.
          </li>
        )}
      </ul>
    </div>
  );
}
