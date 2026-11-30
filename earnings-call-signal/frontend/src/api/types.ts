// Mirrors src/earnings_signal/review/schema.py (the CallReview contract).

export type Verdict = "answered" | "partial" | "deflected";
export type Flag = "none" | "notable" | "unusual" | "insufficient_history";

export interface Turn {
  speaker: string;
  role: string;
  title: string | null;
  text: string;
}

export interface Evidence {
  quote: string;
  verified: boolean;
  part_index: number | null;
  char_start: number | null;
  char_end: number | null;
}

export interface SubQuestion {
  question: string;
  verdict: Verdict;
}

export interface Exchange {
  exchange_id: string;
  order: number;
  analyst: string | null;
  firm: string | null;
  executives: string[];
  primary_executive: string | null;
  question: string;
  question_turns: Turn[];
  answer_turns: Turn[];
  verdict: Verdict;
  sub_questions: SubQuestion[];
  deflection_types: string[];
  reason: string;
  evidence: Evidence[];
  topics: string[];
  asks_number: boolean;
  gives_number: boolean;
  rules: { verdict: Verdict; evasion_score: number; hedging_score: number; directness_score: number };
  scorer: {
    method: "llm" | "rules_fallback";
    model: string | null;
    prompt_version: string | null;
    attempts: number;
    first_pass_quotes_verified: boolean | null;
    note: string | null;
    scored_at: string;
  };
}

export interface HistoryPoint {
  call_id: string;
  fiscal_quarter: string;
  call_date: string;
  value: number | null;
}

export interface ExecMetric {
  executive: string;
  title: string | null;
  metric: string;
  label: string;
  unit: string;
  value: number | null;
  n_answers: number;
  history: HistoryPoint[];
  baseline_mean: number | null;
  baseline_sd: number | null;
  z: number | null;
  flag: Flag;
}

export interface Summary {
  questions: number;
  answered: number;
  partial: number;
  deflected: number;
  answered_share: number | null;
  largest_change: {
    executive: string;
    metric: string;
    label: string;
    value: number | null;
    baseline_mean: number | null;
    z: number;
  } | null;
}

export interface CallReview {
  schema_version: string;
  call_id: string;
  company: string;
  ticker: string;
  fiscal_quarter: string;
  period_label: string | null;
  call_date: string;
  source_url: string | null;
  origin: "library" | "upload" | "fixture";
  executives: { name: string; title: string | null; role: string | null }[];
  summary: Summary;
  exchanges: Exchange[];
  exec_metrics: ExecMetric[];
  pressure: { topic: string; call_id: string; fiscal_quarter: string; questions: number; partial: number; deflected: number }[];
  pressure_calls: { call_id: string; fiscal_quarter: string; call_date: string; questions: number }[];
  market: {
    available: boolean;
    ticker: string | null;
    benchmark: string | null;
    anchor_close_date: string | null;
    reaction_end_date: string | null;
    reaction_return: number | null;
    benchmark_return: number | null;
    excess_return: number | null;
    note: string;
    source: string | null;
  };
  provenance: {
    transcript_source: string | null;
    transcript_format: string | null;
    generated_at: string;
    code_commit: string | null;
    scorer_methods: Record<string, number>;
    model: string | null;
    prompt_version: string | null;
    quotes_total: number;
    quotes_verified: number;
    library_calls_used_for_history: string[];
  };
  warnings: string[];
}

export interface CallIndexEntry {
  call_id: string;
  company: string;
  ticker: string;
  fiscal_quarter: string;
  period_label: string | null;
  call_date: string;
  origin: "library" | "upload";
  questions: number;
  methods: Record<string, number>;
  generated_at: string;
  answered?: number;
  partial?: number;
  deflected?: number;
  model?: string | null;
}

export interface Status {
  ollama: { running: boolean; model_available: boolean; host: string; error?: string; models?: string[] };
  model: string;
  library_calls: number;
  uploads: number;
  evaluation_available: boolean;
}

export interface Job {
  job_id: string;
  status: "queued" | "running" | "done" | "error";
  step: "queued" | "parsing" | "pairing" | "scoring" | "comparing" | "building" | "done";
  done: number;
  total: number;
  call_id: string | null;
  error: string | null;
  note: string | null;
}

interface Report {
  n: number;
  accuracy: number | null;
  macro_f1: number | null;
  weighted_kappa: number | null;
}

export interface Evaluation {
  available: boolean;
  generated_at?: string;
  primary_model?: string;
  judges?: string[];
  exchanges?: number;
  items_all_judges?: number;
  agreement?: { fleiss_kappa: number | null; all_agree_share: number | null } | null;
  leave_one_out?: Record<string, Report | null>;
  rules_vs_consensus?: Report | null;
  placebo?: {
    pairs: number;
    verdict_shares: Record<Verdict, number | null>;
    real_verdict_shares: Record<Verdict, number | null>;
  } | null;
  stability?: { setting: string; rescored: number; same_verdict_share: number | null } | null;
  quote_validity?: { quotes_total: number; quotes_verified: number };
  voice_baseline_alpha?: number;
}
