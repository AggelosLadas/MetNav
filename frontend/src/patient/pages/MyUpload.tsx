import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type ChangeEvent } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import { useAuth } from "../../auth/AuthProvider";
import { UnlinkedState } from "../components/UnlinkedState";

const STATUS_LABELS: Record<string, string> = {
  uploaded: "Received",
  processing: "Looking through it…",
  extracted: "Added to your file",
  failed: "Couldn't read it",
};

export function MyUpload() {
  const { user } = useAuth();
  const patientId = user?.patient_id;
  const qc = useQueryClient();
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const docs = useQuery({
    queryKey: ["documents", patientId],
    queryFn: () => api.listDocuments(patientId!),
    enabled: patientId != null,
  });

  const upload = useMutation({
    mutationFn: (file: File) => api.uploadDocument(patientId!, file),
    onSuccess: (r) => {
      setMsg(
        r.observation_count > 0
          ? `Thanks — we added ${r.observation_count} new ${
              r.observation_count === 1 ? "piece" : "pieces"
            } of information from your report.`
          : "Thanks — your report was received."
      );
      qc.invalidateQueries({ queryKey: ["documents", patientId] });
      qc.invalidateQueries({ queryKey: ["profile", patientId] });
      qc.invalidateQueries({ queryKey: ["recommendation", patientId] });
    },
    onError: (e: Error) => setMsg("Sorry, something went wrong: " + e.message),
    onSettled: () => setBusy(false),
  });

  const remove = useMutation({
    mutationFn: (id: number) => api.deleteDocument(patientId!, id),
    onSuccess: () => setMsg("File removed."),
    onError: (e: Error) => setMsg("Couldn't remove: " + e.message),
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ["documents", patientId] });
      qc.invalidateQueries({ queryKey: ["profile", patientId] });
    },
  });

  function onFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    setMsg(null);
    upload.mutate(f);
    e.target.value = "";
  }

  if (!patientId) return <UnlinkedState />;

  return (
    <div>
      <Link to="/" className="text-sm text-slate-500 hover:text-slate-700">
        ← Back home
      </Link>
      <h1 className="text-2xl font-semibold mt-2 mb-1">Send reports</h1>
      <p className="text-slate-600 mb-6">
        Share a lab result, food diary, wearable summary, or any other health
        document with your care team. PDF, PNG, or JPG.
      </p>

      <div className="card">
        <label
          className={`btn-primary cursor-pointer ${busy ? "opacity-60" : ""}`}
        >
          {busy ? "Sending…" : "Choose a file"}
          <input
            type="file"
            className="hidden"
            accept="application/pdf,image/png,image/jpeg,image/webp"
            disabled={busy}
            onChange={onFile}
          />
        </label>
        {msg && (
          <div className="text-sm rounded p-2 mt-3 border border-slate-200 bg-slate-50">
            {msg}
          </div>
        )}
      </div>

      <h2 className="font-semibold mt-6 mb-2">What you've sent</h2>
      <div className="card">
        <ul className="space-y-2">
          {docs.data?.map((d) => (
            <li
              key={d.id}
              className="border border-slate-100 rounded p-3 text-sm"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-medium text-slate-800">
                  {d.filename}
                </span>
                <span
                  className={`chip ${
                    d.status === "extracted"
                      ? "bg-emerald-50 text-emerald-700"
                      : d.status === "failed"
                      ? "bg-rose-50 text-rose-700"
                      : "bg-slate-100 text-slate-600"
                  }`}
                >
                  {STATUS_LABELS[d.status] ?? d.status}
                </span>
              </div>
              {d.extraction_summary && (
                <div className="text-slate-600 text-xs mt-2 line-clamp-2">
                  {d.extraction_summary}
                </div>
              )}
              {d.error_message && (
                <div className="text-rose-600 text-xs mt-2">
                  {d.error_message}
                </div>
              )}
              <button
                className="text-xs text-rose-600 hover:text-rose-700 mt-2 disabled:text-slate-300"
                disabled={remove.isPending}
                onClick={() => {
                  if (confirm(`Remove ${d.filename}?`)) {
                    remove.mutate(d.id);
                  }
                }}
              >
                Remove
              </button>
            </li>
          ))}
          {docs.data && docs.data.length === 0 && (
            <li className="text-slate-400 text-sm">
              Nothing sent yet. Use "Choose a file" above.
            </li>
          )}
        </ul>
      </div>
    </div>
  );
}
