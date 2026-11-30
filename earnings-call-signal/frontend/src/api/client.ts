import { useQuery } from "@tanstack/react-query";
import type { CallIndexEntry, CallReview, Status } from "./types";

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
