import { CATEGORY_LABELS, type ObservationCategory } from "../lib/types";

interface Props {
  coverage: number;
  observationCount: number;
  countsByCategory: Record<string, number>;
  categories: ObservationCategory[];
}

/**
 * Compact coverage indicator: shows just the % and observation count, with
 * the per-category breakdown surfaced via a native title-tooltip on hover.
 */
export function CoverageGauge({
  coverage,
  observationCount,
  countsByCategory,
  categories,
}: Props) {
  const pct = Math.round(coverage * 100);
  const tone =
    coverage >= 0.7
      ? "text-emerald-700 bg-emerald-50 border-emerald-200"
      : coverage >= 0.4
      ? "text-amber-700 bg-amber-50 border-amber-200"
      : "text-rose-700 bg-rose-50 border-rose-200";

  // Title tooltip = per-category breakdown
  const lines = categories.map((c) => {
    const n = countsByCategory[c] ?? 0;
    return `${CATEGORY_LABELS[c]}: ${n}`;
  });
  const tooltip = lines.join("\n");

  return (
    <div
      className={`card flex items-center justify-between cursor-help ${tone}`}
      title={tooltip}
    >
      <div>
        <div className="text-[10px] uppercase tracking-wide opacity-80">Profile coverage</div>
        <div className="text-xs opacity-80 mt-0.5">
          {observationCount} observation{observationCount === 1 ? "" : "s"}{" "}
          <span className="opacity-60">(hover for breakdown)</span>
        </div>
      </div>
      <div className="text-3xl font-semibold tabular-nums">{pct}%</div>
    </div>
  );
}
