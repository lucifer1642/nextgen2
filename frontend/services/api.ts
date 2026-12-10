import { DashboardSummary, User, VerificationCase } from "@/types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "";   // "" = same origin (proxied by next.config.mjs)

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem("idsecure_token");
}

export function setAuth(token: string, user: User) {
  localStorage.setItem("idsecure_token", token);
  localStorage.setItem("idsecure_user", JSON.stringify(user));
}

export function clearAuth() {
  localStorage.removeItem("idsecure_token");
  localStorage.removeItem("idsecure_user");
}

export function getStoredUser(): User | null {
  if (typeof window === "undefined") return null;
  const raw = localStorage.getItem("idsecure_user");
  if (!raw) return null;
  try {
    return JSON.parse(raw) as User;
  } catch {
    return null;
  }
}

async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (res.status === 401 && typeof window !== "undefined") {
    clearAuth();
    window.location.href = "/login";
    throw new Error("Session expired. Please log in again.");
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json() as Promise<T>;
}

export async function fetchAuthorizedBlobUrl(path: string): Promise<string> {
  const token = getToken();
  const res = await fetch(`${API_BASE}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new Error("Failed to fetch protected resource");
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export const api = {
  login: (email: string, password: string) =>
    apiFetch<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  logout: () => apiFetch("/api/auth/logout", { method: "POST" }),
  me: () => apiFetch<User>("/api/auth/me"),

  uploadDocument: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiFetch<{ file_uuid: string; original_filename: string }>("/api/verification/upload", {
      method: "POST",
      body: fd,
    });
  },
  processDocument: (file_uuid: string, apply_perspective = false, selfie_uuid: string | null = null) =>
    apiFetch<VerificationCase>("/api/verification/process", {
      method: "POST",
      body: JSON.stringify({ file_uuid, apply_perspective, selfie_uuid }),
    }),
  getCase: (caseId: string) => apiFetch<VerificationCase>(`/api/verification/${caseId}`),
  getHistory: (params: URLSearchParams) =>
    apiFetch<{ total: number; page: number; page_size: number; items: any[] }>(`/api/verification/history?${params.toString()}`),
  submitCase: (caseId: string, payload: { recommendation: string; notes: string; field_corrections: Record<string, string> }) =>
    apiFetch<VerificationCase>(`/api/verification/${caseId}/submit`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  submitReview: (caseId: string, payload: { decision: string; notes: string; field_corrections: Record<string, string> }) =>
    apiFetch<VerificationCase>(`/api/verification/${caseId}/review`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getDashboardSummary: () => apiFetch<DashboardSummary>("/api/dashboard/summary"),
  getAnalytics: () => apiFetch<any>("/api/dashboard/analytics"),
  getModels: () => apiFetch<{ models: any[]; datasets: any[] }>("/api/models"),
  getModelMetrics: () => apiFetch<any>("/api/models/metrics"),

  getUsers: () => apiFetch<{ users: User[] }>("/api/admin/users"),
  createUser: (payload: { email: string; full_name: string; password: string; role: string }) =>
    apiFetch<User>("/api/admin/users", { method: "POST", body: JSON.stringify(payload) }),
  updateUser: (id: number, payload: { full_name?: string; role?: string; is_active?: boolean }) =>
    apiFetch(`/api/admin/users/${id}`, { method: "PUT", body: JSON.stringify(payload) }),
  getAuditLogs: () => apiFetch<{ logs: any[]; retention_days: number }>("/api/admin/audit-logs"),
  updateRetention: (retention_days: number) =>
    apiFetch("/api/admin/settings", { method: "PUT", body: JSON.stringify({ retention_days }) }),
};
