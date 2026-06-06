import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useAuth } from "../auth/AuthProvider";

export function PatientsList() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const { data, isLoading, error } = useQuery({
    queryKey: ["patients"],
    queryFn: api.listPatients,
  });
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({
    full_name: "",
    mrn: "",
    sex: "",
    date_of_birth: "",
    notes: "",
  });
  const create = useMutation({
    mutationFn: async () =>
      api.createPatient({
        full_name: form.full_name,
        mrn: form.mrn || null,
        sex: form.sex || null,
        date_of_birth: form.date_of_birth || null,
        notes: form.notes || null,
      } as any),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["patients"] });
      setOpen(false);
      setForm({ full_name: "", mrn: "", sex: "", date_of_birth: "", notes: "" });
    },
  });

  function submit(e: FormEvent) {
    e.preventDefault();
    create.mutate();
  }

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h1 className="text-xl font-semibold">Patient panel</h1>
        {user?.role !== "patient" && (
          <button className="btn-primary" onClick={() => setOpen((v) => !v)}>
            {open ? "Cancel" : "Add patient"}
          </button>
        )}
      </div>

      {open && (
        <form onSubmit={submit} className="card grid grid-cols-1 md:grid-cols-2 gap-3 mb-6">
          <div>
            <label className="label">Full name</label>
            <input
              className="input"
              value={form.full_name}
              onChange={(e) => setForm({ ...form, full_name: e.target.value })}
              required
            />
          </div>
          <div>
            <label className="label">MRN</label>
            <input
              className="input"
              value={form.mrn}
              onChange={(e) => setForm({ ...form, mrn: e.target.value })}
            />
          </div>
          <div>
            <label className="label">Sex</label>
            <input
              className="input"
              value={form.sex}
              onChange={(e) => setForm({ ...form, sex: e.target.value })}
              placeholder="F / M / X"
            />
          </div>
          <div>
            <label className="label">Date of birth</label>
            <input
              className="input"
              type="date"
              value={form.date_of_birth}
              onChange={(e) => setForm({ ...form, date_of_birth: e.target.value })}
            />
          </div>
          <div className="md:col-span-2">
            <label className="label">Notes</label>
            <textarea
              className="input"
              rows={2}
              value={form.notes}
              onChange={(e) => setForm({ ...form, notes: e.target.value })}
            />
          </div>
          {create.error && (
            <div className="md:col-span-2 text-sm text-red-600">{(create.error as Error).message}</div>
          )}
          <div className="md:col-span-2 flex justify-end">
            <button className="btn-primary" disabled={create.isPending}>
              {create.isPending ? "Saving…" : "Save patient"}
            </button>
          </div>
        </form>
      )}

      {isLoading && <div className="text-slate-500">Loading patients…</div>}
      {error && <div className="text-red-600 text-sm">{(error as Error).message}</div>}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {data?.map((p) => (
          <Link
            to={`/patients/${p.id}`}
            key={p.id}
            className="card hover:shadow-md transition block"
          >
            <div className="flex items-center justify-between mb-2">
              <div className="font-semibold text-slate-900">{p.full_name}</div>
              <span className="chip bg-brand-50 text-brand-700">{p.mrn ?? "—"}</span>
            </div>
            <div className="text-xs text-slate-500">
              {p.sex ?? "—"} · DOB {p.date_of_birth ?? "—"}
            </div>
            {p.notes && (
              <div className="text-sm text-slate-600 mt-2 line-clamp-2">{p.notes}</div>
            )}
          </Link>
        ))}
        {data && data.length === 0 && (
          <div className="text-slate-500 text-sm">No patients yet — add one to begin.</div>
        )}
      </div>
    </div>
  );
}
