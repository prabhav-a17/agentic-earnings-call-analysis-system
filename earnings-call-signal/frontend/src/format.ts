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

export function periodLabel(period: string | null | undefined): string {
  return period ? period.replace("-", "–") : "";
}

export function pct(value: number | null | undefined, digits = 0): string {
  return value == null ? "–" : `${(value * 100).toFixed(digits)}%`;
}

export const VERDICT_LABEL: Record<Verdict, string> = {
  answered: "Answered",
  partial: "Partial",
  deflected: "Deflected",
};

export const TYPE_LABEL: Record<string, string> = {
  policy_refusal: "Policy refusal",
  deferral: "Deferral",
  pivot: "Pivot",
  generic: "Generic",
  non_numeric: "No number given",
  different_question: "Different question",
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
  other: "Other",
};

export function modelLabel(model: string | null | undefined): string {
  return (model ?? "").replace(/^ollama:/, "");
}

export function wordCount(text: string): number {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}
