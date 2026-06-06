import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { PgxFinding } from "../lib/types";

function phenotypeColor(p?: string | null): string {
  if (!p) return "bg-slate-100 text-slate-600";
  const s = p.toLowerCase();
  if (s.includes("poor") || s.includes("homozygous risk")) return "bg-rose-50 text-rose-700 border border-rose-200";
  if (s.includes("intermediate") || s.includes("decreased") || s.includes("heterozygous")) return "bg-amber-50 text-amber-700 border border-amber-200";
  if (s.includes("ultra") || s.includes("rapid")) return "bg-purple-50 text-purple-700 border border-purple-200";
  if (s.includes("normal") || s.includes("reference") || s.includes("protective")) return "bg-emerald-50 text-emerald-700 border border-emerald-200";
  return "bg-slate-100 text-slate-600";
}

function FindingRow({ f }: { f: PgxFinding }) {
  return (
    <tr className="border-b border-slate-100 align-top">
      <td className="py-3 px-2">
        <div className="font-semibold">{f.gene}</div>
        {f.rsid && <div className="text-xs text-slate-400 font-mono">{f.rsid}</div>}
        {f.source && (
          <span
            className={`chip text-[10px] mt-1 ${
              f.source === "pharmcat" ? "bg-brand-50 text-brand-700" : "bg-slate-100 text-slate-600"
            }`}
          >
            {f.source}
          </span>
        )}
      </td>
      <td className="py-3 px-2">
        {f.diplotype && <div className="font-mono text-sm">{f.diplotype}</div>}
        {f.genotype && <div className="font-mono text-sm">{f.genotype}</div>}
        {f.activity_score !== null && f.activity_score !== undefined && (
          <div className="text-xs text-slate-500">activity {f.activity_score.toFixed(1)}</div>
        )}
        {f.risk_allele && f.risk_allele_count !== null && f.risk_allele_count !== undefined && (
          <div className="text-xs text-slate-500">
            {f.risk_allele_count}× {f.risk_allele} risk allele
          </div>
        )}
      </td>
      <td className="py-3 px-2">
        {f.phenotype && (
          <span className={`chip ${phenotypeColor(f.phenotype)} text-xs`}>{f.phenotype}</span>
        )}
        {f.trait && <div className="text-xs text-slate-500 mt-1">{f.trait}</div>}
        {f.interpretation && <div className="text-xs text-slate-600 mt-1 italic">{f.interpretation}</div>}
      </td>
      <td className="py-3 px-2">
        {f.affected_drugs.length > 0 && (
          <div className="flex flex-wrap gap-1 mb-1">
            {f.affected_drugs.map((d) => (
              <span key={d} className="chip bg-slate-100 text-slate-700 text-[11px]">
                {d}
              </span>
            ))}
          </div>
        )}
        {f.drug_implications.length > 0 && (
          <ul className="text-xs text-slate-700 list-disc ml-4">
            {f.drug_implications.map((imp, i) => (
              <li key={i}>{imp}</li>
            ))}
          </ul>
        )}
      </td>
    </tr>
  );
}

export function PharmacogenomicsPanel({ patientId }: { patientId: number }) {
  const q = useQuery({
    queryKey: ["pgx", patientId],
    queryFn: () => api.pgxReport(patientId),
  });

  if (q.isLoading)
    return (
      <div className="card text-slate-500 text-sm">Loading pharmacogenomic report…</div>
    );
  if (q.error)
    return (
      <div className="card text-red-600 text-sm">{(q.error as Error).message}</div>
    );
  if (!q.data) return null;

  const findings = q.data.findings;
  const hasAny = findings.length > 0;

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="font-semibold text-lg">Pharmacogenomics</h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Per-gene findings for SLC22A1, SLC47A1, TCF7L2, GLP1R, KCNJ11, ABCC8, PPARG, CYP2C9,
            CYP2C19, SLCO1B1.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`chip text-xs ${
              q.data.pharmcat_used
                ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                : "bg-amber-50 text-amber-700 border border-amber-200"
            }`}
          >
            PharmCAT: {q.data.pharmcat_used ? "used" : `${q.data.pharmcat_mode} (fallback)`}
          </span>
        </div>
      </div>

      {!hasAny ? (
        <div className="text-sm text-slate-500 italic">
          No pharmacogenomic findings yet — upload a VCF for this patient via the panel on the
          right.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 text-xs uppercase tracking-wide">
                <th className="text-left py-2 px-2 w-32">Gene</th>
                <th className="text-left py-2 px-2 w-40">Diplotype / Genotype</th>
                <th className="text-left py-2 px-2 w-64">Phenotype</th>
                <th className="text-left py-2 px-2">Drugs &amp; clinical implications</th>
              </tr>
            </thead>
            <tbody>
              {findings.map((f, i) => (
                <FindingRow key={`${f.gene}-${f.rsid ?? i}`} f={f} />
              ))}
            </tbody>
          </table>
        </div>
      )}

      {q.data.missing_genes.length > 0 && (
        <div className="text-xs text-slate-400 mt-3">
          No call for: {q.data.missing_genes.join(", ")}
        </div>
      )}
    </div>
  );
}
