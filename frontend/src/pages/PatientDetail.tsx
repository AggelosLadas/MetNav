import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { CategoryCard } from "../components/CategoryCard";
import { CoverageGauge } from "../components/CoverageGauge";
import { DocumentsListCard } from "../components/DocumentsListCard";
import { HeaderMetrics } from "../components/HeaderMetrics";
import { PharmacogenomicsPanel } from "../components/PharmacogenomicsPanel";
import { SparklineGrid } from "../components/MetricSparkline";
import { UploadDocsCard } from "../components/UploadDocsCard";
import { VcfUpload } from "../components/VcfUpload";
import type { ObservationCategory } from "../lib/types";

const ALL_CATEGORIES: ObservationCategory[] = [
  "glycemic",
  "body_composition",
  "vitals",
  "lipids",
  "liver",
  "renal",
  "activity",
  "sleep",
  "nutrition",
  "stress_mh",
  "genomic",
  "microbiome",
  "adherence",
  "gut",
  "environmental",
];

interface CategoryGroup {
  title: string;
  subtitle: string;
  categories: ObservationCategory[];
}

const GROUPS: CategoryGroup[] = [
  {
    title: "Glycemic control",
    subtitle: "Primary endpoint for T2D / metabolic syndrome",
    categories: ["glycemic"],
  },
  {
    title: "Cardiometabolic",
    subtitle: "Lipids, vitals — drives CV risk stratification",
    categories: ["lipids", "vitals"],
  },
  {
    title: "Hepatorenal function",
    subtitle: "Determines pharmacotherapy eligibility (metformin, GLP-1, SGLT2)",
    categories: ["liver", "renal"],
  },
  {
    title: "Lifestyle",
    subtitle: "Modifiable drivers — diet, movement, sleep, mood",
    categories: ["activity", "sleep", "nutrition", "stress_mh"],
  },
  {
    title: "Multi-omics",
    subtitle: "Genomic PRS, microbiome composition — informs personalization",
    categories: ["genomic", "microbiome"],
  },
  {
    title: "Behavioural & environmental",
    subtitle: "Adherence, gut symptoms, lifestyle context",
    categories: ["adherence", "gut", "environmental"],
  },
];

export function PatientDetail() {
  const { id } = useParams();
  const patientId = Number(id);
  const patient = useQuery({
    queryKey: ["patient", patientId],
    queryFn: () => api.getPatient(patientId),
  });
  const obs = useQuery({
    queryKey: ["observations", patientId],
    queryFn: () => api.listObservations(patientId),
  });
  const profile = useQuery({
    queryKey: ["profile", patientId],
    queryFn: () => api.profile(patientId),
  });

  if (patient.isLoading) return <div className="text-slate-500">Loading…</div>;
  if (patient.error)
    return <div className="text-red-600 text-sm">{(patient.error as Error).message}</div>;
  const p = patient.data!;
  const observations = obs.data ?? [];

  // Categories grouped by GROUPS, plus a "Body composition" carve-out:
  // BC is moved inline next to the name, so we don't duplicate it as a
  // card below.
  const inlineCategories = new Set<ObservationCategory>(["body_composition"]);
  const otherCategories = ALL_CATEGORIES.filter((c) => !inlineCategories.has(c));

  return (
    <div className="space-y-6">
      <header className="flex items-start justify-between gap-4">
        <div>
          <Link to="/" className="text-sm text-slate-500 hover:text-slate-700">
            ← Back to patients
          </Link>
          <h1 className="text-2xl font-semibold mt-1">{p.full_name}</h1>
          <div className="text-sm text-slate-500">
            {p.mrn ?? "no MRN"} · {p.sex ?? "—"} · DOB {p.date_of_birth ?? "—"}
            {p.height_cm ? ` · ${p.height_cm} cm` : ""}
          </div>
          <HeaderMetrics observations={observations} />
          {p.notes && <div className="text-sm text-slate-600 mt-2 max-w-2xl">{p.notes}</div>}
        </div>
        <div className="flex flex-col gap-2 shrink-0">
          <Link to={`/patients/${p.id}/module2`} className="btn-secondary">
            ML Prediction Engine →
          </Link>
          <Link to={`/patients/${p.id}/recommendation`} className="btn-primary">
            Generate recommendation →
          </Link>
        </div>
      </header>

      {/* Top row: coverage + uploads + VCF */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {profile.data && (
          <CoverageGauge
            coverage={profile.data.feature_coverage}
            observationCount={profile.data.observation_count}
            countsByCategory={profile.data.observation_count_by_category}
            categories={ALL_CATEGORIES}
          />
        )}
        <UploadDocsCard patientId={patientId} />
        <VcfUpload patientId={patientId} />
      </div>

      {/* Trend strip — only if patient has serial data */}
      <SparklineGrid
        observations={observations}
        metrics={[
          { category: "glycemic", key: "hba1c_pct", label: "HbA1c (%)", color: "#dc2626" },
          { category: "glycemic", key: "fasting_glucose_mgdl", label: "FPG", color: "#dc2626" },
          { category: "body_composition", key: "weight_kg", label: "Weight (kg)", color: "#7c3aed" },
          { category: "lipids", key: "ldl_mgdl", label: "LDL", color: "#0891b2" },
          { category: "lipids", key: "triglycerides_mgdl", label: "TG", color: "#0891b2" },
          { category: "liver", key: "alt_u_l", label: "ALT (U/L)", color: "#ea580c" },
          { category: "renal", key: "egfr_ml_min_173", label: "eGFR", color: "#0d9488" },
          { category: "vitals", key: "systolic_mmhg", label: "Systolic BP", color: "#be123c" },
        ]}
      />

      {/* Category cards, grouped by priority */}
      {GROUPS.map((g) => {
        const cats = g.categories.filter((c) => otherCategories.includes(c));
        const has_any = cats.some((c) => observations.some((o) => o.category === c));
        return (
          <section key={g.title}>
            <div className="flex items-baseline gap-3 mb-2 ml-1">
              <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-600">
                {g.title}
              </h2>
              <span className="text-xs text-slate-400">{g.subtitle}</span>
              {!has_any && (
                <span className="chip bg-slate-100 text-slate-500 text-[10px]">no data</span>
              )}
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {cats.map((c) => (
                <CategoryCard key={c} category={c} observations={observations} />
              ))}
            </div>
          </section>
        );
      })}

      <PharmacogenomicsPanel patientId={patientId} />

      <DocumentsListCard patientId={patientId} />
    </div>
  );
}
