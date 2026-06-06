import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TrajectoryOut } from "../lib/types";

const COLORS: Record<TrajectoryOut["biomarker"], string> = {
  hba1c: "#dc2626",
  weight_kg: "#7c3aed",
  cv_risk_10yr: "#ea580c",
  fib4: "#0891b2",
};

const LABELS: Record<TrajectoryOut["biomarker"], string> = {
  hba1c: "HbA1c",
  weight_kg: "Weight",
  cv_risk_10yr: "CV risk (10y)",
  fib4: "FIB-4",
};

export function TrajectoryChart({ traj }: { traj: TrajectoryOut }) {
  const imputed = !!traj.baseline_imputed || traj.baseline === null;
  if (imputed) {
    return (
      <div className="border border-amber-200 bg-amber-50/40 rounded p-3 text-xs">
        <div className="flex items-center justify-between">
          <div className="font-medium text-sm text-amber-800">
            {LABELS[traj.biomarker]} <span className="text-slate-400 text-xs">({traj.units})</span>
          </div>
          <span className="chip bg-amber-100 text-amber-800 text-[10px]">no baseline data</span>
        </div>
        <p className="text-amber-700 mt-2">
          We have no recorded baseline for this biomarker. Upload labs/CGM to see a personalized trajectory.
        </p>
      </div>
    );
  }
  const baselineVal = traj.baseline as number;
  const data = [
    { months: 0, value: baselineVal, lower: baselineVal, upper: baselineVal, band: [baselineVal, baselineVal] },
    ...traj.points.map((p) => ({
      months: p.months,
      value: p.value,
      lower: p.lower,
      upper: p.upper,
      band: [p.lower, p.upper],
    })),
  ];
  const color = COLORS[traj.biomarker];
  return (
    <div className="border border-slate-100 rounded p-3">
      <div className="flex items-center justify-between mb-1">
        <div className="font-medium text-sm">
          {LABELS[traj.biomarker]} <span className="text-slate-400 text-xs">({traj.units})</span>
        </div>
        <div className="text-xs text-slate-500">
          baseline {baselineVal.toFixed(2)} → m24 {traj.points[traj.points.length - 1].value.toFixed(2)}
        </div>
      </div>
      <div className="h-32">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 5, right: 5, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="months" tick={{ fontSize: 11 }} tickFormatter={(v) => `m${v}`} />
            <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
            <Tooltip
              contentStyle={{ fontSize: 12 }}
              formatter={(v: number) => v.toFixed(2)}
              labelFormatter={(v) => `month ${v}`}
            />
            <Area
              type="monotone"
              dataKey="band"
              stroke="none"
              fill={color}
              fillOpacity={0.15}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="value"
              stroke={color}
              strokeWidth={2}
              dot={{ r: 3 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function TrajectoryGrid({ trajectories }: { trajectories: TrajectoryOut[] }) {
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-lg">Projected trajectories (no intervention)</h3>
        <span className="text-xs text-slate-500">6 / 12 / 24-month forecast · shaded band = 80% CI</span>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {trajectories.map((t) => (
          <TrajectoryChart key={t.biomarker} traj={t} />
        ))}
      </div>
    </div>
  );
}
