import { Link, NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../auth/AuthProvider";

function navClass({ isActive }: { isActive: boolean }) {
  return isActive
    ? "text-brand-600 font-medium"
    : "text-slate-600 hover:text-slate-900";
}

export function PatientShell() {
  const { logout } = useAuth();

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-3xl mx-auto px-6 h-14 flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2">
            <div className="w-8 h-8 rounded bg-brand-500 text-white grid place-items-center font-bold">
              M
            </div>
            <span className="font-semibold tracking-tight">MetNav</span>
            <span className="text-xs text-slate-400">Your health</span>
          </Link>
          <nav className="flex items-center gap-4 text-sm">
            <NavLink to="/" end className={navClass}>
              Home
            </NavLink>
            <NavLink to="/my/data" className={navClass}>
              My data
            </NavLink>
            <NavLink to="/my/plan" className={navClass}>
              My plan
            </NavLink>
            <NavLink to="/my/upload" className={navClass}>
              Send reports
            </NavLink>
            <span className="text-slate-300">|</span>
            <button className="btn-ghost" onClick={logout}>
              Sign out
            </button>
          </nav>
        </div>
      </header>
      <main className="max-w-3xl mx-auto px-6 py-10">
        <Outlet />
      </main>
    </div>
  );
}
