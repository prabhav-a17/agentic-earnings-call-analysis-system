import type { Verdict } from "./api/types";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function quarterLabel(fq: string): string {
  const match = /^FY(\d{4})Q(\d)$/.exec(fq);
  return match ? `Q${match[2]} FY${match[1]}` : fq;
}

export function dateLabel(iso: string | null | undefined): string {
  if (!iso) return "";
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return `${MONTHS[m - 1]} ${d}, ${y}`;
}

/** "Q1 FY2027 (Jul–Sep 2026)": the fiscal quarter a call reported and the calendar months it covers. */
export function callPeriodLabel(c: { fiscal_quarter: string; period?: { months: string | null } | null }): string {
  const months = c.period?.months;
  return `${quarterLabel(c.fiscal_quarter)}${months ? ` (${months})` : ""}`;
}

/** A percentage change with a sign: two decimals under 1% so a small move never shows as "−0.0%". */
export function signedPct(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return "–";
  const v = x * 100;
  const digits = Math.abs(v) < 1 ? 2 : 1;
  const text = Math.abs(v).toFixed(digits);
  if (Number(text) === 0) return `0.${"0".repeat(digits)}%`;
  return `${v > 0 ? "+" : "−"}${text}%`;
}

export function periodLabel(period: string | null | undefined): string {
  return period ? period.replace("-", "–") : "";
}

export function pct(value: number | null | undefined, digits = 0): string {
  return value == null ? "–" : `${(value * 100).toFixed(digits)}%`;
}

// Plain words for a first-time reader. "Dodged" is the app's word for the rubric's "deflected".
export const VERDICT_LABEL: Record<Verdict, string> = {
  answered: "Answered",
  partial: "Partly answered",
  deflected: "Dodged",
};

export const VERDICT_MEANING: Record<Verdict, string> = {
  answered: "They gave what was asked: a number, a direction, a timeline, or a clear reason.",
  partial: "They answered some of it, or stayed vague where a specific was asked.",
  deflected: "They didn't give what was asked. They declined, changed the subject, or stayed general.",
};

export const TYPE_LABEL: Record<string, string> = {
  policy_refusal: "Said they don't share that",
  deferral: "Said it's too early, or later",
  pivot: "Changed the subject",
  generic: "Vague, no specifics",
  non_numeric: "Asked for a number, got none",
  different_question: "Answered a different question",
};

export const TOPIC_LABEL: Record<string, string> = {
  data_center_demand: "Data center demand",
  supply_capacity: "Supply and capacity",
  gross_margin: "Gross margin",
  china_export: "China and export controls",
  networking: "Networking",
  gaming_pc: "Gaming and PC",
  auto_robotics: "Automotive and robotics",
  sovereign_ai: "Sovereign AI",
  competition_custom: "Competition and custom chips",
  product_roadmap: "Product roadmap",
  inference_software: "Inference and software",
  capital_return_spending: "Capital return and spending",
  demand: "Demand",
  margins: "Margins",
  capital_return: "Capital return",
  competition: "Competition",
  guidance: "Guidance",
  supply: "Supply",
  pricing: "Pricing",
  investment: "Investment",
  other: "Other",
};

export function modelLabel(model: string | null | undefined): string {
  return (model ?? "").replace(/^ollama:/, "");
}

export function wordCount(text: string): number {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

export function shorten(text: string, max = 220): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= max) return clean;
  const cut = clean.slice(0, max);
  return cut.slice(0, cut.lastIndexOf(" ")) + "\u2026";
}

const COMPACT = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", notation: "compact", maximumFractionDigits: 1 });
const DOLLARS = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });

export function money(value: number | null | undefined, unit: string | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "\u2013";
  return unit === "USD-per-shares" ? DOLLARS.format(value) : COMPACT.format(value);
}
