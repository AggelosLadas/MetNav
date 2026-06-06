import { useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthProvider";

export function LoginPage() {
  const { login, user } = useAuth();
  const nav = useNavigate();
  const [email, setEmail] = useState("clinician@metnav.dev");
  const [password, setPassword] = useState("metnav-demo");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // If we're already signed in (e.g. token in localStorage), bounce to /.
  // This MUST be in an effect — calling nav() during render is a React rule
  // violation that can leave the shell in a half-mounted state after a
  // role change.
  useEffect(() => {
    if (user) nav("/", { replace: true });
  }, [user, nav]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await login(email, password);
      nav("/", { replace: true });
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen grid place-items-center px-4">
      <div className="w-full max-w-md">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-10 h-10 rounded-lg bg-brand-500 text-white grid place-items-center font-bold text-lg">
            M
          </div>
          <div>
            <h1 className="text-xl font-semibold">MetNav</h1>
            <div className="text-sm text-slate-500">Metabolic Intervention Navigator</div>
          </div>
        </div>
        <form onSubmit={submit} className="card space-y-4">
          <h2 className="text-lg font-semibold">Sign in</h2>
          <div>
            <label className="label">Email</label>
            <input
              className="input"
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
          </div>
          <div>
            <label className="label">Password</label>
            <input
              className="input"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </div>
          {error && (
            <div className="text-sm text-red-600 bg-red-50 border border-red-100 rounded p-2">
              {error}
            </div>
          )}
          <button className="btn-primary w-full" disabled={busy} type="submit">
            {busy ? "Signing in…" : "Sign in"}
          </button>
          <div className="text-xs text-slate-500">
            Demo accounts (after running <code>python -m app.knowledge_base.seed</code>):
            <ul className="mt-1 ml-4 list-disc">
              <li>
                <code>clinician@metnav.dev</code> / <code>metnav-demo</code>
              </li>
              <li>
                <code>patient@metnav.dev</code> / <code>metnav-demo</code>
              </li>
            </ul>
          </div>
        </form>
      </div>
    </div>
  );
}
