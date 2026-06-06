import { Link } from "react-router-dom";
import { useAuth } from "../../auth/AuthProvider";
import { UnlinkedState } from "../components/UnlinkedState";

function NavCard({
  to,
  title,
  description,
}: {
  to: string;
  title: string;
  description: string;
}) {
  return (
    <Link to={to} className="card hover:shadow-md transition block">
      <div className="font-semibold text-slate-900 mb-1">{title}</div>
      <div className="text-sm text-slate-600">{description}</div>
    </Link>
  );
}

export function Home() {
  const { user } = useAuth();
  const firstName = user?.full_name?.split(" ")[0] ?? "there";

  if (user && user.patient_id == null) {
    return <UnlinkedState />;
  }

  return (
    <div>
      <h1 className="text-3xl font-semibold tracking-tight mb-2">
        Hello, {firstName}.
      </h1>
      <p className="text-slate-600 mb-8 text-lg">
        Here's where things stand today.
      </p>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <NavCard
          to="/my/data"
          title="My data"
          description="What we have on file about your health."
        />
        <NavCard
          to="/my/plan"
          title="My plan"
          description="What your care team suggests, in plain language."
        />
        <NavCard
          to="/my/upload"
          title="Send reports"
          description="Share lab results, food diaries, or wearable summaries."
        />
      </div>
    </div>
  );
}
