import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, type ChangeEvent } from "react";
import { api } from "../api/client";

export function UploadDocsCard({ patientId }: { patientId: number }) {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const upload = useMutation({
    mutationFn: async (file: File) => api.uploadDocument(patientId, file),
    onSuccess: (r) => {
      setMsg(
        `Extracted ${r.observation_count} observation${
          r.observation_count === 1 ? "" : "s"
        }.`
      );
      qc.invalidateQueries({ queryKey: ["observations", patientId] });
      qc.invalidateQueries({ queryKey: ["documents", patientId] });
      qc.invalidateQueries({ queryKey: ["profile", patientId] });
      qc.invalidateQueries({ queryKey: ["module2", patientId] });
    },
    onError: (e: Error) => setMsg(e.message),
    onSettled: () => setBusy(false),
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
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold">Documents</h3>
        <label
          className={`btn-primary cursor-pointer ${busy ? "opacity-60" : ""}`}
        >
          {busy ? "Extracting…" : "Upload PDF/image"}
          <input
            type="file"
            className="hidden"
            accept="application/pdf,image/png,image/jpeg,image/webp"
            disabled={busy}
            onChange={onFile}
          />
        </label>
      </div>
      <p className="text-xs text-slate-500">
        LLM vision pass maps content into all 15 metabolic categories
        (glycemic, lipids, liver, renal, genomic, microbiome, …). Uploaded
        files appear at the bottom of the page.
      </p>
      {msg && (
        <div className="text-sm rounded p-2 mt-3 border border-slate-200 bg-slate-50">
          {msg}
        </div>
      )}
    </div>
  );
}
