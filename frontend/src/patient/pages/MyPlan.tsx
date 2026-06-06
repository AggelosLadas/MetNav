import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import { useAuth } from "../../auth/AuthProvider";
import type { InterventionPrediction, SafetyCheck } from "../../lib/types";
import { UnlinkedState } from "../components/UnlinkedState";
import {
  PATIENT_INTERVENTION_LABELS,
  likelihoodBand,
  type LikelihoodTone,
} from "../lib/labels";

const BAND_STYLES: Record<LikelihoodTone, string> = {
  high: "bg-emerald-50 text-emerald-700 border-emerald-200",
  mid: "bg-amber-50 text-amber-700 border-amber-200",
  low: "bg-slate-50 text-slate-500 border-slate-200",
};

function InterventionRow({ p }: { p: InterventionPrediction }) {
  const band = likelihoodBand(p.probability_of_response);
  return (
    <li className="flex items-center justify-between py-3 text-sm">
      <span className="text-slate-700">
        {PATIENT_INTERVENTION_LABELS[p.intervention] ?? p.intervention}
      </span>
      <span className={`chip border ${BAND_STYLES[band.tone]}`}>
        {band.label}
      </span>
    </li>
  );
}

function SafetyBlock({ safety }: { safety: SafetyCheck[] }) {
  const flagged = safety.filter(
    (s) =>
      s.severity !== "none" ||
      s.drug_interactions.length > 0 ||
      s.contraindications.length > 0 ||
      s.monitoring.length > 0
  );
  if (flagged.length === 0) return null;
  return (
    <div className="card">
      <h2 className="font-semibold mb-2">Things to watch for</h2>
      <ul className="space-y-3">
        {flagged.map((s) => (
          <li key={s.intervention} className="text-sm">
            <div className="font-medium text-slate-800">
              {PATIENT_INTERVENTION_LABELS[s.intervention] ?? s.intervention}
            </div>
            {s.monitoring.length > 0 && (
              <div className="text-slate-600 mt-1">
                Keep an eye on: {s.monitoring.join(", ")}.
              </div>
            )}
            {s.contraindications.length > 0 && (
              <div className="text-slate-600 mt-1">
                Reasons to avoid: {s.contraindications.join(", ")}.
              </div>
            )}
            {s.drug_interactions.length > 0 && (
              <div className="text-slate-600 mt-1">
                Other medicines to mention: {s.drug_interactions.join(", ")}.
              </div>
            )}
          </li>
        ))}
      </ul>
      <p className="text-xs text-slate-500 mt-3">
        Talk these over with your clinician — they have the full picture.
      </p>
    </div>
  );
}

export function MyPlan() {
  const { user } = useAuth();
  const patientId = user?.patient_id;

  const rec = useQuery({
    queryKey: ["recommendation", patientId],
    queryFn: () => api.recommendation(patientId!),
    enabled: patientId != null,
    staleTime: 5 * 60_000,
    retry: false,
  });

  if (!patientId) return <UnlinkedState />;

  const errorMsg = rec.error ? (rec.error as Error).message : "";
  const noData = errorMsg.includes("No observations");

  return (
    <div>
      <Link to="/" className="text-sm text-slate-500 hover:text-slate-700">
        ← Back home
      </Link>
      <h1 className="text-2xl font-semibold mt-2 mb-1">My plan</h1>
      <p className="text-slate-600 mb-6">
        What your care team's tools suggest, in plain language.
      </p>

      {rec.isLoading && (
        <div className="text-slate-500">
          Putting your plan together — this can take a moment…
        </div>
      )}

      {rec.error && (
        <div className="card">
          <p className="font-medium text-slate-800">
            {noData
              ? "We don't have any health data on file yet."
              : "We couldn't build your plan right now."}
          </p>
          <p className="text-sm text-slate-600 mt-2">
            {noData ? (
              <>
                <Link
                  to="/my/upload"
                  className="text-brand-600 hover:text-brand-700"
                >
                  Send a report
                </Link>{" "}
                so your care team has something to work with.
              </>
            ) : (
              errorMsg
            )}
          </p>
        </div>
      )}

      {rec.data && (
        <div className="space-y-4">
          <div className="card">
            <h2 className="font-semibold mb-1">
              What seems most likely to help
            </h2>
            <p className="text-lg font-medium text-slate-900">
              {PATIENT_INTERVENTION_LABELS[
                rec.data.top_recommendation.intervention
              ] ?? rec.data.top_recommendation.intervention}
            </p>
          </div>

          {rec.data.patient_explanation && (
            <div className="card">
              <h2 className="font-semibold mb-2">Why</h2>
              <p className="text-slate-700 whitespace-pre-line">
                {rec.data.patient_explanation}
              </p>
            </div>
          )}

          <div className="card">
            <h2 className="font-semibold mb-1">All the options we looked at</h2>
            <ul className="divide-y divide-slate-100">
              {rec.data.predictions.map((p) => (
                <InterventionRow key={p.intervention} p={p} />
              ))}
            </ul>
          </div>

          <SafetyBlock safety={rec.data.safety} />

          <p className="text-xs text-slate-500">
            Updated {new Date(rec.data.generated_at).toLocaleString()}. This is
            a suggestion to discuss with your clinician — not a prescription.
          </p>
        </div>
      )}
    </div>
  );
}
