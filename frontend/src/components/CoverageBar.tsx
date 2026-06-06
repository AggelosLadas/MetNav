export function CoverageBar({ coverage }: { coverage: number }) {
  const pct = Math.round(coverage * 100);
  const color =
    coverage >= 0.7
      ? "bg-emerald-500"
      : coverage >= 0.4
      ? "bg-amber-500"
      : "bg-rose-500";
  return (
    <div>
      <div className="flex items-center justify-between text-xs text-slate-500 mb-1">
        <span>Feature coverage</span>
        <span>{pct}%</span>
      </div>
      <div className="h-2 rounded bg-slate-100 overflow-hidden">
        <div className={`h-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}
