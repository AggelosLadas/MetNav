import type {
  AdherenceOut,
  BaselineRiskOut,
  DocumentItem,
  InterventionResponseOut,
  Module2InterventionId,
  Module2Response,
  Observation,
  ObservationCategory,
  PatientMatchedStudies,
  Patient,
  PgxReport,
  PredictResponse,
  ProfileResponse,
  ProfileStratification,
  RecommendationResponse,
  Study,
  StudyUploadResponse,
  User,
  VcfUploadResponse,
} from "../lib/types";

const TOKEN_KEY = "metnav.token";

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}
export function setToken(t: string | null) {
  if (t) localStorage.setItem(TOKEN_KEY, t);
  else localStorage.removeItem(TOKEN_KEY);
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (!headers.has("Content-Type") && init.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const r = await fetch(path, { ...init, headers });
  if (!r.ok) {
    // Read the body exactly once. The previous version called r.json()
    // and then r.text() in a catch — but the first await starts consuming
    // the stream, so the fallback threw "body stream already read"
    // whenever the response wasn't JSON (e.g. Vite proxy errors when the
    // backend is down).
    const text = await r.text();
    let detail = text || r.statusText;
    if (text) {
      try {
        const j = JSON.parse(text);
        detail = j.detail || JSON.stringify(j);
      } catch {
        // Non-JSON body — keep the raw text as the detail.
      }
    }
    throw new Error(`${r.status} ${detail}`);
  }
  if (r.status === 204) return undefined as T;
  return (await r.json()) as T;
}

export const api = {
  login: (email: string, password: string) =>
    request<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  me: () => request<User>("/api/users/me"),
  health: () =>
    request<{ status: string; version: string; llm_provider: string }>("/api/health"),

  listPatients: () => request<Patient[]>("/api/patients"),
  getPatient: (id: number) => request<Patient>(`/api/patients/${id}`),
  createPatient: (body: Partial<Patient>) =>
    request<Patient>("/api/patients", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  updatePatient: (id: number, body: Partial<Patient>) =>
    request<Patient>(`/api/patients/${id}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  listObservations: (patientId: number, category?: ObservationCategory) => {
    const q = category ? `?category=${category}` : "";
    return request<Observation[]>(`/api/patients/${patientId}/observations${q}`);
  },
  createObservation: (patientId: number, body: Partial<Observation>) =>
    request<Observation>(`/api/patients/${patientId}/observations`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  listDocuments: (patientId: number) =>
    request<DocumentItem[]>(`/api/patients/${patientId}/documents`),
  uploadDocument: (patientId: number, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<{
      id: number;
      status: string;
      extraction_summary: string | null;
      observation_count: number;
    }>(`/api/patients/${patientId}/documents`, {
      method: "POST",
      body: fd,
    });
  },
  reextractDocument: (patientId: number, documentId: number) =>
    request<{
      id: number;
      status: string;
      extraction_summary: string | null;
      observations_removed: number;
      observations_added: number;
    }>(`/api/patients/${patientId}/documents/${documentId}/reextract`, {
      method: "POST",
    }),
  deleteDocument: (patientId: number, documentId: number) =>
    request<void>(`/api/patients/${patientId}/documents/${documentId}`, {
      method: "DELETE",
    }),

  profile: (patientId: number) =>
    request<ProfileResponse>(`/api/patients/${patientId}/profile`),
  predict: (patientId: number) =>
    request<PredictResponse>(`/api/patients/${patientId}/predict`),
  recommendation: (patientId: number, force = false) =>
    request<RecommendationResponse>(
      `/api/patients/${patientId}/agent/recommendation${force ? "?force=true" : ""}`,
      { method: "POST" }
    ),
  clearRecommendationCache: (patientId: number) =>
    request<void>(`/api/patients/${patientId}/agent/recommendation/cache`, {
      method: "DELETE",
    }),

  // --- Module 2 ----------------------------------------------------------
  stratification: (patientId: number) =>
    request<ProfileStratification>(`/api/patients/${patientId}/stratification`),
  risk: (patientId: number) =>
    request<BaselineRiskOut>(`/api/patients/${patientId}/risk`),
  module2: (patientId: number) =>
    request<Module2Response>(`/api/patients/${patientId}/module2`),
  interventionResponse: (
    patientId: number,
    intervention: Module2InterventionId,
    duration_months: number,
    intensity: "low" | "moderate" | "high"
  ) =>
    request<InterventionResponseOut>(`/api/patients/${patientId}/intervention-response`, {
      method: "POST",
      body: JSON.stringify({ intervention, duration_months, intensity }),
    }),
  adherence: (
    patientId: number,
    intervention: Module2InterventionId,
    duration_months: number,
    intensity: "low" | "moderate" | "high"
  ) =>
    request<AdherenceOut>(`/api/patients/${patientId}/adherence`, {
      method: "POST",
      body: JSON.stringify({ intervention, duration_months, intensity }),
    }),

  // --- Genomics (VCF / PharmCAT) ----------------------------------------
  uploadVcf: (patientId: number, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<VcfUploadResponse>(`/api/patients/${patientId}/genomics/vcf`, {
      method: "POST",
      body: fd,
    });
  },
  pgxReport: (patientId: number) =>
    request<PgxReport>(`/api/patients/${patientId}/genomics/report`),

  // --- Clinical study RAG ------------------------------------------------
  listStudies: () => request<Study[]>("/api/studies"),
  uploadStudy: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<StudyUploadResponse>("/api/studies/upload", {
      method: "POST",
      body: fd,
    });
  },
  deleteStudy: (id: number) =>
    request<void>(`/api/studies/${id}`, { method: "DELETE" }),
  reingestStudy: (id: number) =>
    request<StudyUploadResponse>(`/api/studies/${id}/reingest`, { method: "POST" }),
  matchedStudies: (patientId: number, intervention?: string, k = 5) => {
    const params = new URLSearchParams({ k: String(k) });
    if (intervention) params.set("intervention", intervention);
    return request<PatientMatchedStudies>(
      `/api/patients/${patientId}/matched-studies?${params}`
    );
  },
};
