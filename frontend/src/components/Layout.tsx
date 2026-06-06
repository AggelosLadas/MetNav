import { Link, NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../auth/AuthProvider";

export function Layout() {
  const { user, logout } = useAuth();
  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-7xl mx-auto px-6 h-14 flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2">
            <div className="w-8 h-8 rounded bg-brand-500 text-white grid place-items-center font-bold">
              M
            </div>
            <span className="font-semibold tracking-tight">MetNav</span>
            <span className="text-xs text-slate-400">Metabolic Intervention Navigator</span>
          </Link>
          <nav className="flex items-center gap-5 text-sm">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                isActive ? "text-brand-600 font-medium" : "text-slate-600 hover:text-slate-900"
              }
            >
              Patients
            </NavLink>
            <NavLink
              to="/studies"
              className={({ isActive }) =>
                isActive ? "text-brand-600 font-medium" : "text-slate-600 hover:text-slate-900"
              }
            >
              Studies
            </NavLink>
            <span className="text-slate-300">|</span>
            <span className="text-slate-600">
              {user?.full_name}{" "}
              <span className="chip bg-slate-100 text-slate-600 ml-1">{user?.role}</span>
            </span>
            <button className="btn-ghost" onClick={logout}>
              Sign out
            </button>
          </nav>
        </div>
      </header>
      <main className="max-w-7xl mx-auto px-6 py-6">
        <Outlet />
      </main>
    </div>
  );
}
