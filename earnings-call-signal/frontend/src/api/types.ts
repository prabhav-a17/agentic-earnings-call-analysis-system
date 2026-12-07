// Mirrors src/earnings_signal/review/schema.py (the CallReview contract).

export type Verdict = "answered" | "partial" | "deflected";
export type Flag = "none" | "notable" | "unusual" | "insufficient_history";

/** How an answer turn's speaker is known. null: the published transcript names them. */
export type SpeakerBasis = "transcript" | "hand-off" | "introduced" | "user" | "addressed" | "the other executive" | "voice" | "only executive";

export interface Turn {
  speaker: string;
  role: string;
  title: string | null;
  text: string;
  speaker_basis?: SpeakerBasis | null;
  speaker_note?: string | null;
}

/** transcript / named: certain; guess: a best guess; unknown: "Management". */
export type SpeakerStatus = "transcript" | "named" | "guess" | "unknown";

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

/* ---------- Trader brief (/api/brief) ---------- */

export type MeasureFlag = "unusual" | "notable" | "typical" | "too_new";

export interface Comparison {
  metric: string;
  name: string;
  group: "voice" | "words";
  help: string;
  origin: string;
  source: "real" | "none";
  headline?: boolean;
  measured: string;
  meaning: string;
  low_text: string;
  high_text: string;
  value: number;
  usual: number | null;
  low: number | null;
  high: number | null;
  min: number | null;
  max: number | null;
  value_text: string;
  usual_text: string;
  n_prior: number;
  calls_prior: number;
  pct: number | null;
  z: number | null;
  flag: MeasureFlag;
  direction: "up" | "down" | null;
  word: string | null;
  note: string;
  note_source: string;
}

export interface BriefExchange extends Exchange {
  speaker: string;
  speaker_status?: SpeakerStatus;
  speaker_note?: string | null;
  audio_url: string | null;
  measures: Comparison[];
  listen_score: number;
}

export interface BriefCall {
  call_id: string;
  fiscal_quarter: string;
  call_date: string | null;
  period_label?: string | null;
  origin?: string;
  questions: number;
  answered: number;
  partial: number;
  deflected: number;
  period?: CallPeriod;
}

export interface Quote {
  speaker: string | null;
  call_id?: string | null;
  text: string | null;
}

export interface Guidance {
  metric: string | null;
  period: string | null;
  unit: string | null;
  prior: string | null;
  current: string | null;
  status: string | null;
  statement: string | null;
  prior_quote: Quote | null;
  current_quote: Quote | null;
}

export interface Takeaway {
  topic: string | null;
  statement: string | null;
  kind: string | null;
  quote: string | null;
  speaker: string | null;
  section: string | null;
}

export interface ExecutiveCard {
  name: string;
  role: string | null;
  title: string | null;
  answers: number;
  guessed?: number;
  questions_led: number;
  dodged: number;
  measures: Comparison[];
}

export interface FinancialRow {
  metric: string;
  value: number;
  unit: string | null;
  start: string | null;
  end: string;
  frame: string | null;
  filing: string | null;
  prior_value: number | null;
  prior_end: string | null;
  /** Change from the quarter right before (none when that quarter isn't in the data). */
  change: number | null;
  year_ago_value?: number | null;
  year_ago_end?: string | null;
  /** Change from the same quarter a year earlier. */
  change_yoy?: number | null;
  /** A fourth quarter worked out as the full year minus the first nine months (from the 10-K). */
  derived?: boolean;
}

export type DataKind = "real" | "mixed" | "none";

export type StepState = "waiting" | "running" | "done" | "failed";

export interface AnalysisJob {
  ticker: string;
  state: "none" | "running" | "done" | "failed" | "blocked" | "busy";
  company?: string;
  started_at?: string;
  finished_at?: string | null;
  error?: string | null;
  steps?: { id: string; label: string; state: StepState; detail: string | null }[];
  log?: string[];
  result?: { calls: number; exchanges: Record<string, number>; named_answers: Record<string, string>; voice_answers: Record<string, number>; scorer: string } | null;
}

export interface AnalyzeRequirements {
  whisper: boolean;
  whisper_model: boolean;
  ollama: { running: boolean; model_available: boolean; host: string };
  ready: boolean;
  missing: string[];
}

export interface BriefFinancials {
  available: boolean;
  snapshot_at: string | null;
  latest_period_end: string | null;
  headline: FinancialRow[];
  all: FinancialRow[];
  source: string | null;
  /** The latest quarter in the data ended well before this call: the quarter it reported isn't in yet. */
  stale?: boolean;
}

/** The fiscal quarter a call reported, from the company's SEC filings when available. */
export interface CallPeriod {
  fiscal_quarter: string;
  label: string;
  months: string | null;
  end: string | null;
  source: string | null;
  stated: string;
  corrected: boolean;
}

export interface BriefCompany {
  ticker: string;
  name: string;
  sector: string | null;
  industry: string | null;
  in_sp500: boolean;
}

/** A company with no analyzed call yet. */
export interface PendingBrief {
  schema: string;
  ticker: string;
  analyzed: false;
  company: BriefCompany;
  analysis: AnalysisJob;
  requirements: AnalyzeRequirements;
  financials: BriefFinancials;
  data: { qa: DataKind; words: DataKind; voice: DataKind; financials: DataKind; stock: DataKind; guidance: DataKind };
}

export interface Brief {
  schema: string;
  ticker: string;
  company: BriefCompany;
  analyzed: true;
  analysis?: AnalysisJob;
  calls: BriefCall[];
  call: {
    call_id: string;
    fiscal_quarter: string;
    call_date: string | null;
    period_label: string | null;
    origin: string;
    source_url?: string | null;
    transcript?: string | null;
    period?: CallPeriod;
  };
  data: { qa: DataKind; words: DataKind; voice: DataKind; financials: DataKind; stock: DataKind; guidance: DataKind };
  summary: Summary;
  history: BriefCall[];
  executives: { name: string; title: string | null; role: string | null }[];
  people?: { name: string; title: string | null; role: string | null; calls: number }[];
  warnings: string[];
  scorer: { methods: Record<string, number>; model: string | null };
  exchanges: BriefExchange[];
  listen_first: { exchange_id: string; order: number; score: number }[];
  top_changes: (Comparison & { exchange_id: string; order: number; speaker: string; speaker_status?: SpeakerStatus })[];
  open_questions: {
    exchange_id: string;
    order: number;
    analyst: string | null;
    firm: string | null;
    speaker: string;
    speaker_status?: SpeakerStatus;
    question: string;
    topics: string[];
  }[];
  guidance: Guidance[];
  takeaways: Takeaway[];
  executive_cards: ExecutiveCard[];
  financials: BriefFinancials;
  market: CallReview["market"];
  measures: { id: string; name: string; group: string; help: string; origin: string }[];
}

export interface NotesReply {
  scope: string;
  status: "llm" | "cached" | "template";
  model: string | null;
  notes: Record<string, string>;
}

export interface CompanyHit {
  ticker: string;
  name: string;
  sector: string | null;
  analyzed: boolean;
  calls: number;
}

export interface BriefStatus {
  notes_model: string;
  ollama: { running: boolean; model_available: boolean; host: string };
  analyze?: AnalyzeRequirements;
}
