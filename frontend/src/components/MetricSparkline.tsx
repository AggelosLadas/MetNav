import { Line, LineChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";
import type { Observation } from "../lib/types";

/**
 * Inline sparkline for a single metric across a patient's observations
 * within one category. Renders nothing when there are fewer than two
 * data points (no trend to show).
 */
export function MetricSparkline({
  observations,
  category,
  metricKey,
  color = "#3556d5",
  label,
}: {
  observations: Observation[];
  category: string;
  metricKey: string;
  color?: string;
  label?: string;
}) {
  const points = observations
    .filter((o) => o.category === category)
    .map((o) => ({
      date: o.observed_on,
      value: (o.metrics as Record<string, unknown>)[metricKey],
    }))
    .filter((p) => typeof p.value === "number")
    .sort((a, b) => a.date.localeCompare(b.date)) as { date: string; value: number }[];

  if (points.length < 2) return null;
  const first = points[0].value;
  const last = points[points.length - 1].value;
  const delta = last - first;
  const direction = Math.abs(delta) < 0.001 ? "→" : delta > 0 ? "↑" : "↓";
  const deltaColor = delta > 0 ? "text-rose-600" : delta < 0 ? "text-emerald-600" : "text-slate-500";

  return (
    <div className="border border-slate-100 rounded p-2 bg-slate-50/40">
      <div className="flex items-center justify-between text-[11px] mb-1">
        <span className="font-medium text-slate-700">{label ?? metricKey.replace(/_/g, " ")}</span>
        <span className={`tabular-nums ${deltaColor}`}>
          {direction} {delta > 0 ? "+" : ""}
          {delta.toFixed(2)}
        </span>
      </div>
      <div className="h-10">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 2, right: 2, left: 0, bottom: 0 }}>
            <YAxis domain={["auto", "auto"]} hide />
            <Tooltip
              contentStyle={{ fontSize: 11, padding: "4px 8px" }}
              labelFormatter={(label) => label as string}
              formatter={(v: number) => v.toFixed(2)}
            />
            <Line
              type="monotone"
              dataKey="value"
              stroke={color}
              strokeWidth={1.8}
              dot={{ r: 2 }}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

/**
 * Helper: render whichever sparklines have multiple data points across
 * a list of (category, metric) pairs. Returns null when none apply.
 */
export function SparklineGrid({
  observations,
  metrics,
}: {
  observations: Observation[];
  metrics: { category: string; key: string; label?: string; color?: string }[];
}) {
  const available = metrics.filter((m) => {
    const count = observations.filter(
      (o) =>
        o.category === m.category &&
        typeof (o.metrics as Record<string, unknown>)[m.key] === "number"
    ).length;
    return count >= 2;
  });
  if (available.length === 0) return null;
  return (
    <div className="grid grid-cols-2 lg:grid-cols-3 gap-2 mt-3">
      {available.map((m) => (
        <MetricSparkline
          key={`${m.category}-${m.key}`}
          observations={observations}
          category={m.category}
          metricKey={m.key}
          label={m.label}
          color={m.color}
        />
      ))}
    </div>
  );
}
