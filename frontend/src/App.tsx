import { Navigate, Route, Routes } from "react-router-dom";
import { useAuth } from "./auth/AuthProvider";
import { Layout } from "./components/Layout";
import { LoginPage } from "./pages/Login";
import { Module2Page } from "./pages/Module2";
import { PatientsList } from "./pages/PatientsList";
import { PatientDetail } from "./pages/PatientDetail";
import { RecommendationPage } from "./pages/Recommendation";
import { StudiesPage } from "./pages/Studies";
import { PatientShell } from "./patient/PatientShell";
import { Home } from "./patient/pages/Home";
import { MyData } from "./patient/pages/MyData";
import { MyPlan } from "./patient/pages/MyPlan";
import { MyUpload } from "./patient/pages/MyUpload";

function Protected({ children }: { children: JSX.Element }) {
  const { user, loading } = useAuth();
  if (loading) return <div className="p-8 text-slate-500">Loading…</div>;
  if (!user) return <Navigate to="/login" replace />;
  return children;
}

export default function App() {
  const { user, loading } = useAuth();

  // Until auth resolves we don't know the user's role, so we can't pick a
  // route tree. Render a neutral loading screen instead of mounting routes —
  // otherwise a deep link like /my/data would hit the catch-all and bounce
  // to / before the patient tree gets a chance to claim it.
  if (loading) {
    return <div className="p-8 text-slate-500">Loading…</div>;
  }

  const isPatient = user?.role === "patient";

  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        path="/"
        element={
          // The key forces a full remount of the protected subtree when the
          // role flips between patient and HCP — defends against any stale
          // mount of the wrong shell after a sign-out / sign-in cycle.
          <Protected key={isPatient ? "patient-shell" : "hcp-shell"}>
            {isPatient ? <PatientShell /> : <Layout />}
          </Protected>
        }
      >
        {isPatient ? (
          <>
            <Route index element={<Home />} />
            <Route path="my/data" element={<MyData />} />
            <Route path="my/plan" element={<MyPlan />} />
            <Route path="my/upload" element={<MyUpload />} />
          </>
        ) : (
          <>
            <Route index element={<PatientsList />} />
            <Route path="patients/:id" element={<PatientDetail />} />
            <Route path="patients/:id/module2" element={<Module2Page />} />
            <Route path="patients/:id/recommendation" element={<RecommendationPage />} />
            <Route path="studies" element={<StudiesPage />} />
          </>
        )}
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
