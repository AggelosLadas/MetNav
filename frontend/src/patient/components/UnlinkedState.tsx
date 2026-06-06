import { useAuth } from "../../auth/AuthProvider";

export function UnlinkedState() {
  const { user } = useAuth();
  const firstName = user?.full_name?.split(" ")[0] ?? "there";
  return (
    <div className="card">
      <h1 className="text-2xl font-semibold mb-2">Welcome, {firstName}</h1>
      <p className="text-slate-600">
        Your clinician hasn't connected your account to your record yet.
        You'll be able to see your data here once they do.
      </p>
    </div>
  );
}
