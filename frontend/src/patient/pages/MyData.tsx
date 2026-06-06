import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import { useAuth } from "../../auth/AuthProvider";
import { UnlinkedState } from "../components/UnlinkedState";
import { PATIENT_CATEGORY_LABELS, PATIENT_CATEGORY_ORDER } from "../lib/labels";

export function MyData() {
  const { user } = useAuth();
  const patientId = user?.patient_id;

  const profile = useQuery({
    queryKey: ["profile", patientId],
    queryFn: () => api.profile(patientId!),
    enabled: patientId != null,
  });

  if (!patientId) return <UnlinkedState />;

  const coverage = profile.data
    ? Math.round(profile.data.feature_coverage * 100)
    : null;
  const counts = profile.data?.observation_count_by_category ?? {};
  const total = profile.data?.observation_count ?? 0;

  return (
    <div>
      <Link to="/" className="text-sm text-slate-500 hover:text-slate-700">
        ← Back home
      </Link>
      <h1 className="text-2xl font-semibold mt-2 mb-1">My data</h1>
      <p className="text-slate-600 mb-6">
        What we have on file about your health, in plain language.
      </p>

      {profile.isLoading && <div className="text-slate-500">Loading…</div>}
      {profile.error && (
        <div className="card text-rose-700 bg-rose-50 border-rose-100">
          We couldn't load your data: {(profile.error as Error).message}
        </div>
      )}

      {profile.data && (
        <>
          <div className="card mb-4">
            <div className="flex items-baseline justify-between mb-2">
              <h2 className="font-semibold">How complete is the picture?</h2>
              <span className="text-sm text-slate-500">
                {total} {total === 1 ? "entry" : "entries"}
              </span>
            </div>
            {coverage != null && (
              <>
                <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className="h-full bg-brand-500 transition-all"
                    style={{ width: `${coverage}%` }}
                  />
                </div>
                <p className="text-sm text-slate-600 mt-2">
                  We have about {coverage}% of the picture today. The more your
                  care team has, the better the plan they can suggest.
                </p>
              </>
            )}
          </div>

          <h2 className="font-semibold mb-2">What we've collected</h2>
          <div className="card">
            <ul className="divide-y divide-slate-100">
              {PATIENT_CATEGORY_ORDER.map((c) => {
                const n = counts[c] ?? 0;
                return (
                  <li
                    key={c}
                    className="flex justify-between py-2 text-sm"
                  >
                    <span className="text-slate-700">
                      {PATIENT_CATEGORY_LABELS[c]}
                    </span>
                    <span
                      className={
                        n > 0
                          ? "text-slate-900 font-medium"
                          : "text-slate-400"
                      }
                    >
                      {n > 0
                        ? `${n} ${n === 1 ? "entry" : "entries"}`
                        : "nothing yet"}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>

          <p className="text-sm text-slate-500 mt-4">
            See something missing?{" "}
            <Link
              to="/my/upload"
              className="text-brand-600 hover:text-brand-700"
            >
              Send a report
            </Link>{" "}
            to fill the gap.
          </p>
        </>
      )}
    </div>
  );
}
