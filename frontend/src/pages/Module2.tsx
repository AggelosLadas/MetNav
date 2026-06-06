import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { AdherenceTable } from "../components/AdherenceTable";
import { InterventionTable } from "../components/InterventionTable";
import { RiskScores } from "../components/RiskScores";
import { StratificationCard } from "../components/StratificationCard";
import { TrajectoryGrid } from "../components/TrajectoryChart";

export function Module2Page() {
  const { id } = useParams();
  const patientId = Number(id);

  const patient = useQuery({
    queryKey: ["patient", patientId],
    queryFn: () => api.getPatient(patientId),
  });
  const bundle = useQuery({
    queryKey: ["module2", patientId],
    queryFn: () => api.module2(patientId),
    // Keep showing the cached payload while a background refetch is in
    // flight. Prevents the panels from disappearing for a few seconds
    // when the staleness clock expires.
    placeholderData: keepPreviousData,
  });

  // Show loader only on the very first fetch (no cached payload yet).
  if (!bundle.data && bundle.isLoading) {
    return <div className="text-slate-500">Running ML engine…</div>;
  }
  // If we have *any* data (even stale), render it. Surface errors as a
  // banner rather than wiping the page.
  if (!bundle.data) {
    return (
      <div className="card border-rose-200 bg-rose-50 text-rose-700 text-sm">
        Could not load Module 2 output: {(bundle.error as Error)?.message || "unknown error"}
      </div>
    );
  }
  const d = bundle.data;

  return (
    <div className="space-y-6">
      <header className="flex items-start justify-between">
        <div>
          <Link
            to={`/patients/${patientId}`}
            className="text-sm text-slate-500 hover:text-slate-700"
          >
            ← Back to patient
          </Link>
          <h1 className="text-2xl font-semibold mt-1">
            ML Prediction Engine — {patient.data?.full_name ?? `Patient #${patientId}`}
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Baseline risk + projected trajectories · intervention response (NN + CATE) · adherence
            survival
          </p>
        </div>
        <Link to={`/patients/${patientId}/recommendation`} className="btn-secondary">
          Open agent recommendation →
        </Link>
      </header>

      <StratificationCard s={d.stratification} />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <RiskScores risk={d.baseline_risk} />
        <TrajectoryGrid trajectories={d.baseline_risk.trajectories} />
      </div>

      <InterventionTable options={d.intervention_options} />
      <AdherenceTable rows={d.adherence} />

      <div className="text-xs text-slate-400">
        Generated {new Date(d.generated_at).toLocaleString()} · profile coverage{" "}
        {Math.round(d.profile_coverage * 100)}%
      </div>
    </div>
  );
}
