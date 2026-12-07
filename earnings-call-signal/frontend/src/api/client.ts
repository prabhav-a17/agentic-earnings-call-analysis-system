import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { AnalysisJob, Brief, BriefStatus, CallIndexEntry, CallReview, CompanyHit, Evaluation, Job, NotesReply, PendingBrief, Status } from "./types";

/** Distinguishes "the local server isn't running" from an error the server reported. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
    readonly offline: boolean,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { signal, headers: { Accept: "application/json" } });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError("Can't reach the local server at 127.0.0.1:8000.", null, true);
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail = (body as { detail?: string } | null)?.detail;
    throw new ApiError(detail || `The server answered ${response.status}.`, response.status, false);
  }
  return body as T;
}

const retry = (failures: number, error: Error) => {
  if (error instanceof ApiError && error.status === 404) return false;
  return failures < 2;
};

export function useStatus() {
  return useQuery({
    queryKey: ["status"],
    queryFn: ({ signal }) => getJson<Status>("/api/review/status", signal),
    refetchInterval: 15_000,
    retry: 0,
  });
}

export function useCalls() {
  return useQuery({
    queryKey: ["calls"],
    queryFn: ({ signal }) => getJson<{ calls: CallIndexEntry[] }>("/api/review/calls", signal),
    select: (data) => data.calls,
    retry,
  });
}

export function useReview(callId: string | undefined) {
  return useQuery({
    queryKey: ["review", callId],
    queryFn: ({ signal }) => getJson<CallReview>(`/api/review/calls/${encodeURIComponent(callId ?? "")}`, signal),
    enabled: Boolean(callId),
    retry,
    staleTime: 60_000,
  });
}

export function useEvaluation() {
  return useQuery({
    queryKey: ["evaluation"],
    queryFn: ({ signal }) => getJson<Evaluation>("/api/review/evaluation", signal),
    retry,
    staleTime: 5 * 60_000,
  });
}

export interface AnalyzeInput {
  file: File;
  ticker: string;
  company: string;
  fiscalQuarter: string;
  callDate: string;
  useModel: boolean;
}

/** Upload a transcript for any ticker; the server analyzes it in the background. */
export function useAnalyze() {
  return useMutation({
    mutationFn: async (input: AnalyzeInput) => {
      const form = new FormData();
      form.append("file", input.file);
      form.append("ticker", input.ticker);
      form.append("company", input.company || input.ticker);
      form.append("fiscal_quarter", input.fiscalQuarter);
      form.append("call_date", input.callDate);
      form.append("use_model", input.useModel ? "true" : "false");
      let response: Response;
      try {
        response = await fetch("/api/review/analyze", { method: "POST", body: form });
      } catch {
        throw new ApiError("Can't reach the local server at 127.0.0.1:8000.", null, true);
      }
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new ApiError(body?.detail || `The server answered ${response.status}.`, response.status, false);
      return body as { job_id: string; call_id: string };
    },
  });
}

export function useJob(jobId: string | null) {
  return useQuery({
    queryKey: ["job", jobId],
    queryFn: ({ signal }) => getJson<Job>(`/api/review/jobs/${jobId}`, signal),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "done" || status === "error" ? false : 1000;
    },
    retry: 2,
  });
}

/* ---------- Trader brief ---------- */

export function useBrief(ticker: string | undefined, callId: string | null) {
  return useQuery({
    queryKey: ["brief", ticker, callId],
    queryFn: ({ signal }) =>
      getJson<Brief | PendingBrief>(`/api/brief/${encodeURIComponent(ticker ?? "")}${callId ? `?call_id=${encodeURIComponent(callId)}` : ""}`, signal),
    enabled: Boolean(ticker),
    retry,
    staleTime: 60_000,
    placeholderData: keepPreviousData,
  });
}

export function useCompanies(query: string) {
  return useQuery({
    queryKey: ["companies", query],
    queryFn: ({ signal }) => getJson<{ companies: CompanyHit[] }>(`/api/brief/companies?q=${encodeURIComponent(query)}&limit=8`, signal),
    select: (data) => data.companies,
    staleTime: 5 * 60_000,
    placeholderData: keepPreviousData,
    retry: 1,
  });
}

/** Local Llama notes for one answer or executive; the page shows template notes until these arrive. */
export function useNotes(ticker: string, callId: string, scope: string, enabled: boolean) {
  return useQuery({
    queryKey: ["notes", ticker, callId, scope],
    queryFn: ({ signal }) =>
      getJson<NotesReply>(
        `/api/brief/${encodeURIComponent(ticker)}/notes?call_id=${encodeURIComponent(callId)}&scope=${encodeURIComponent(scope)}`,
        signal,
      ),
    enabled,
    staleTime: Infinity,
    retry: 0,
  });
}

export function useBriefStatus() {
  return useQuery({
    queryKey: ["brief-status"],
    queryFn: ({ signal }) => getJson<BriefStatus>("/api/brief/status", signal),
    refetchInterval: 20_000,
    retry: 0,
  });
}

/* ---------- Analyze any company (sourcing agent -> Whisper -> labeling agent -> Qwen) ---------- */

export function useAnalysis(ticker: string, enabled: boolean) {
  return useQuery({
    queryKey: ["analysis", ticker],
    queryFn: ({ signal }) => getJson<AnalysisJob>(`/api/brief/${encodeURIComponent(ticker)}/analyze`, signal),
    enabled,
    refetchInterval: (query) => (query.state.data?.state === "running" ? 2500 : false),
    retry: 1,
  });
}

export function useStartAnalysis(ticker: string) {
  return useMutation({
    mutationFn: async (maxCalls: number) => {
      let response: Response;
      try {
        response = await fetch(`/api/brief/${encodeURIComponent(ticker)}/analyze?max_calls=${maxCalls}`, { method: "POST" });
      } catch {
        throw new ApiError("Can't reach the local server at 127.0.0.1:8000.", null, true);
      }
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new ApiError(body?.detail || `The server answered ${response.status}.`, response.status, false);
      return body as AnalysisJob;
    },
  });
}

/** Name the speaker of one answer turn (name null removes the label). The page refetches afterwards. */
export function useLabelSpeaker(ticker: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (label: { call_id: string; exchange_id: string; turn: number; name: string | null }) => {
      let response: Response;
      try {
        response = await fetch(`/api/brief/${encodeURIComponent(ticker)}/speakers`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify(label),
        });
      } catch {
        throw new ApiError("Can't reach the local server at 127.0.0.1:8000.", null, true);
      }
      const body = await response.json().catch(() => null);
      if (!response.ok) {
        const detail = body?.detail;
        throw new ApiError(typeof detail === "string" ? detail : `The server answered ${response.status}.`, response.status, false);
      }
      return body as { ok: boolean; name: string | null };
    },
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["brief", ticker] }),
        queryClient.invalidateQueries({ queryKey: ["notes", ticker] }),
      ]);
    },
  });
}
