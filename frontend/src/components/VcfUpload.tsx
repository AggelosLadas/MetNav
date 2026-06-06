import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, type ChangeEvent } from "react";
import { api } from "../api/client";

export function VcfUpload({ patientId }: { patientId: number }) {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const upload = useMutation({
    mutationFn: async (file: File) => api.uploadVcf(patientId, file),
    onSuccess: (r) => {
      setMsg(
        `${r.pharmcat_used ? "PharmCAT + " : ""}direct SNP caller produced ${r.findings_added} gene findings (${r.rsids_observed}/${r.rsids_total} target rsIDs in VCF). PharmCAT mode: ${r.pharmcat_mode}.`
      );
      qc.invalidateQueries({ queryKey: ["pgx", patientId] });
      qc.invalidateQueries({ queryKey: ["observations", patientId] });
      qc.invalidateQueries({ queryKey: ["documents", patientId] });
      qc.invalidateQueries({ queryKey: ["profile", patientId] });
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
      <div className="flex items-center justify-between">
        <h3 className="font-semibold">Genome (VCF)</h3>
        <label className={`btn-primary cursor-pointer ${busy ? "opacity-60" : ""}`}>
          {busy ? "Processing…" : "Upload .vcf"}
          <input
            type="file"
            className="hidden"
            accept=".vcf,.gz,.bgz"
            disabled={busy}
            onChange={onFile}
          />
        </label>
      </div>
      {msg && (
        <div className="text-sm rounded p-2 mt-2 border border-slate-200 bg-slate-50">{msg}</div>
      )}
    </div>
  );
}
