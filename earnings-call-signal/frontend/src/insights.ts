// Turns the numbers into short plain-English takeaways. Deterministic templates only:
// every sentence is computed from the data on the page, never generated freely.
import type { CallIndexEntry, CallReview, Evaluation, ExecMetric, Flag, Verdict } from "./api/types";
import { dateLabel, pct, plural, quarterLabel, TOPIC_LABEL } from "./format";

export type Tone = "good" | "bad" | "neutral";

export interface Takeaway {
  key: string;
  tone: Tone;
  label: string;
  title: string;
  detail: string;
}

/* ---------- One company's calls ---------- */

export interface Company {
  ticker: string;
  company: string;
  calls: CallIndexEntry[]; // oldest first
  questions: number;
  answered: number;
  partial: number;
  deflected: number;
}

export function companies(index: CallIndexEntry[] | undefined): Company[] {
  const groups = new Map<string, Company>();
  for (const call of index ?? []) {
    const key = call.ticker.toUpperCase();
    const group = groups.get(key) ?? { ticker: key, company: call.company, calls: [], questions: 0, answered: 0, partial: 0, deflected: 0 };
    group.calls.push(call);
    group.questions += call.questions;
    group.answered += call.answered ?? 0;
    group.partial += call.partial ?? 0;
    group.deflected += call.deflected ?? 0;
    groups.set(key, group);
  }
  for (const group of groups.values()) {
    group.calls.sort((a, b) => (a.call_date < b.call_date ? -1 : 1));
    group.company = group.calls[group.calls.length - 1].company;
  }
  return [...groups.values()].sort((a, b) => b.calls.length - a.calls.length || a.ticker.localeCompare(b.ticker));
}

export function answerRate(c: { questions: number; answered?: number }): number | null {
  return c.questions ? (c.answered ?? 0) / c.questions : null;
}

export function companyHeadline(c: Company): string {
  return `Across ${plural(c.calls.length, "earnings call")}, management fully answered ${c.answered} of ${c.questions} analyst questions (${pct(answerRate(c))}).`;
}

export function companyDetail(c: Company): string {
  const rated = c.calls.filter((call) => call.questions > 0);
  if (rated.length < 2) return "Add more calls to see how this changes over time.";
  const rates = rated.map((call) => answerRate(call) ?? 0);
  const high = Math.max(...rates);
  const low = Math.min(...rates);
  const best = rated.filter((_, i) => rates[i] === high);
  const worst = rated.filter((_, i) => rates[i] === low);
  const name = (calls: CallIndexEntry[]) => calls.map((call) => `${quarterLabel(call.fiscal_quarter)} (${call.answered ?? 0} of ${call.questions})`).join(" and ");
  const parts = [`Most direct: ${name(best)}.`, `Least direct: ${name(worst)}.`];
  const latest = rated[rated.length - 1];
  if (worst.includes(latest)) parts.push(worst.length > 1 ? "The latest call ties for the least direct." : "The latest call was the least direct so far.");
  else if (best.includes(latest)) parts.push(best.length > 1 ? "The latest call ties for the most direct." : "The latest call was the most direct so far.");
  return parts.join(" ");
}

/* ---------- One call compared with the same company's earlier calls ---------- */

export interface History {
  earlier: CallIndexEntry[];
  avgRate: number | null;
}

/** Earlier calls for the same ticker (never later ones), from the call index. */
export function history(review: CallReview, index: CallIndexEntry[] | undefined): History {
  const earlier = (index ?? [])
    .filter(
      (c) =>
        c.ticker.toUpperCase() === review.ticker.toUpperCase() &&
        c.call_date < review.call_date &&
        c.answered != null &&
        c.questions > 0,
    )
    .sort((a, b) => (a.call_date < b.call_date ? -1 : 1));
  const questions = earlier.reduce((n, c) => n + c.questions, 0);
  const answered = earlier.reduce((n, c) => n + (c.answered ?? 0), 0);
  return { earlier, avgRate: questions ? answered / questions : null };
}

export function rate(review: CallReview): number | null {
  return review.summary.questions ? review.summary.answered / review.summary.questions : null;
}

export function headline(review: CallReview): string {
  const s = review.summary;
  if (!s.questions) return "No analyst questions were found on this call.";
  if (s.answered === s.questions) return `Management fully answered all ${s.questions} questions.`;
  if (s.answered === 0) return `Management didn't fully answer any of the ${s.questions} questions.`;
  return `Management fully answered ${s.answered} of ${s.questions} questions.`;
}

export function subhead(review: CallReview, h: History): string {
  const s = review.summary;
  const bits: string[] = [];
  if (s.deflected) bits.push(`${s.deflected} ${s.deflected === 1 ? "was" : "were"} dodged`);
  if (s.partial) bits.push(`${s.partial} ${s.partial === 1 ? "was" : "were"} only partly answered`);
  let sentence = bits.length ? `${bits.join(" and ")}.` : "";
  sentence = sentence.charAt(0).toUpperCase() + sentence.slice(1);
  const r = rate(review);
  if (r != null && h.avgRate != null && h.earlier.length) {
    const diff = r - h.avgRate;
    const compare =
      Math.abs(diff) < 0.05 ? "about the same as usual" : diff < 0 ? "fewer full answers than usual" : "more full answers than usual";
    sentence += ` That's ${compare} for ${review.company} (${pct(h.avgRate)} on the ${plural(h.earlier.length, "earlier call")}).`;
  }
  return sentence.trim();
}

/* ---------- Topics ---------- */

export interface TopicStat {
  topic: string;
  label: string;
  questions: number;
  answered: number;
  partial: number;
  deflected: number;
}

export function topicStats(review: CallReview): TopicStat[] {
  const stats = new Map<string, TopicStat>();
  for (const x of review.exchanges) {
    for (const topic of x.topics) {
      const stat = stats.get(topic) ?? { topic, label: TOPIC_LABEL[topic] ?? topic, questions: 0, answered: 0, partial: 0, deflected: 0 };
      stat.questions += 1;
      stat[x.verdict as Verdict] += 1;
      stats.set(topic, stat);
    }
  }
  return [...stats.values()].sort((a, b) => b.questions - a.questions || b.deflected - a.deflected);
}

/** Topics asked on this call that never came up on the earlier calls in the pressure grid. */
export function newTopics(review: CallReview): string[] {
  const earlier = new Set(review.pressure.filter((p) => p.call_id !== review.call_id && p.questions > 0).map((p) => p.topic));
  const hasHistory = review.pressure_calls.some((c) => c.call_id !== review.call_id);
  if (!hasHistory) return [];
  return topicStats(review)
    .filter((t) => t.topic !== "other" && !earlier.has(t.topic))
    .map((t) => t.label);
}

export function topicSentence(review: CallReview): string {
  const topics = topicStats(review).filter((t) => t.topic !== "other");
  if (!topics.length) return "We couldn't match these questions to our topic list.";
  const top = topics[0];
  const held = [...topics].sort((a, b) => b.partial + b.deflected - (a.partial + a.deflected) || b.deflected - a.deflected)[0];
  let sentence = `Analysts asked most about ${top.label.toLowerCase()} (${plural(top.questions, "question")}).`;
  if (held && held.partial + held.deflected > 0) {
    sentence +=
      held.topic === top.topic
        ? ` It was also where management held back most: ${held.partial + held.deflected} of ${held.questions} not fully answered.`
        : ` Management held back most on ${held.label.toLowerCase()}: ${held.partial + held.deflected} of ${held.questions} not fully answered.`;
  }
  return sentence;
}

/* ---------- Executives compared with their own earlier calls ---------- */

export const MEASURE: Record<string, { name: string; help: string }> = {
  answer_words: { name: "Answer length", help: "Typical number of words per answer" },
  hedges_per_100: { name: "Hedging", help: "Phrases like “we think”, “probably” or “over time”, per 100 words" },
  numbers_per_100: { name: "Numbers given", help: "Figures like 75% or $5 billion, per 100 words" },
  deflection_rate: { name: "Questions dodged", help: "Share of the questions aimed at them that were dodged" },
  forward_per_100: { name: "Talk about the future", help: "Phrases like “next year”, “expect” or “guidance”, per 100 words" },
};

export const FLAG_TEXT: Record<Flag, { label: string; className: string }> = {
  unusual: { label: "Very different", className: "bg-deflected-tint text-deflected-ink" },
  notable: { label: "A bit different", className: "bg-partial-tint text-partial-ink" },
  none: { label: "Normal", className: "bg-fill text-ink-2" },
  insufficient_history: { label: "Too new to compare", className: "bg-fill text-ink-3" },
};

// [usual change, large change] wording for each measure, going up and going down.
const CHANGE_PHRASE: Record<string, { up: [string, string]; down: [string, string] }> = {
  answer_words: {
    up: ["gave longer answers than usual", "gave much longer answers than usual"],
    down: ["gave shorter answers than usual", "gave much shorter answers than usual"],
  },
  hedges_per_100: {
    up: ["hedged more than usual", "hedged a lot more than usual"],
    down: ["hedged less than usual", "hedged a lot less than usual"],
  },
  numbers_per_100: {
    up: ["gave more numbers than usual", "gave many more numbers than usual"],
    down: ["gave fewer numbers than usual", "gave far fewer numbers than usual"],
  },
  deflection_rate: {
    up: ["dodged more questions than usual", "dodged many more questions than usual"],
    down: ["dodged fewer questions than usual", "dodged far fewer questions than usual"],
  },
  forward_per_100: {
    up: ["talked about the future more than usual", "talked about the future a lot more than usual"],
    down: ["talked about the future less than usual", "talked about the future a lot less than usual"],
  },
};

export function metricValue(metric: string, value: number | null): string {
  if (value == null) return "–";
  if (metric === "deflection_rate") return pct(value);
  if (metric === "answer_words") return `${Math.round(value)} words`;
  return `${value.toFixed(1)} per 100 words`;
}

export function changePhrase(row: ExecMetric): string {
  const up = (row.value ?? 0) > (row.baseline_mean ?? 0);
  const phrases = CHANGE_PHRASE[row.metric];
  return phrases ? (up ? phrases.up : phrases.down)[row.flag === "unusual" ? 1 : 0] : "changed";
}

export function changeSentence(row: ExecMetric): string {
  return `${row.executive} ${changePhrase(row)}: ${metricValue(row.metric, row.value)} vs ${metricValue(row.metric, row.baseline_mean)} on earlier calls.`;
}

export function notableChanges(review: CallReview): ExecMetric[] {
  return review.exec_metrics
    .filter((row) => (row.flag === "unusual" || row.flag === "notable") && row.z != null && row.n_answers >= 2)
    .sort((a, b) => Math.abs(b.z ?? 0) - Math.abs(a.z ?? 0));
}

export interface ExecGroup {
  executive: string;
  role: string | null;
  answers: number;
  rows: ExecMetric[];
  comparable: boolean;
  changes: ExecMetric[];
  normal: ExecMetric[];
}

/** The label for one measure, in plain words (a single answer is too little to judge). */
export function rowLabel(row: ExecMetric): { label: string; className: string } {
  if (row.flag !== "insufficient_history" && row.n_answers < 2) return { label: "Only 1 answer", className: "bg-fill text-ink-3" };
  return FLAG_TEXT[row.flag];
}

export function execGroups(review: CallReview): ExecGroup[] {
  const roles: Record<string, string | null> = Object.fromEntries(review.executives.map((e) => [e.name, e.role ?? e.title]));
  const order = ["answer_words", "hedges_per_100", "numbers_per_100", "deflection_rate", "forward_per_100"];
  const groups = new Map<string, ExecGroup>();
  for (const row of review.exec_metrics) {
    const group = groups.get(row.executive) ?? {
      executive: row.executive,
      role: roles[row.executive] ?? row.title,
      answers: row.n_answers,
      rows: [],
      comparable: false,
      changes: [],
      normal: [],
    };
    group.rows.push(row);
    if (row.flag !== "insufficient_history" && row.n_answers >= 2) group.comparable = true;
    groups.set(row.executive, group);
  }
  const changed = new Set(notableChanges(review));
  for (const group of groups.values()) {
    group.rows.sort((a, b) => order.indexOf(a.metric) - order.indexOf(b.metric));
    group.changes = group.rows.filter((row) => changed.has(row));
    group.normal = group.rows.filter((row) => row.flag === "none" && row.n_answers >= 2);
  }
  const strength = (g: ExecGroup) => Math.max(0, ...g.changes.map((row) => Math.abs(row.z ?? 0)));
  return [...groups.values()].sort((a, b) => Number(b.comparable) - Number(a.comparable) || strength(b) - strength(a));
}

export function roleChangeNote(review: CallReview, name: string): string | null {
  const warning = review.warnings.find((w) => w.startsWith(`${name}'s role changed`));
  if (!warning) return null;
  const match = /\((\S.*?) before, (.*?) now:/.exec(warning);
  return match ? `${name} moved from ${match[1]} to ${match[2]} on this call.` : `${name}'s role changed on this call.`;
}

/** Warnings rewritten in plain words where we recognise them. */
export function plainWarnings(review: CallReview): string[] {
  return review.warnings.map((w) => {
    const role = /^(.*?)'s role changed/.exec(w);
    if (role) {
      const note = roleChangeNote(review, role[1]);
      return `${note} Keep that in mind when comparing with earlier calls.`;
    }
    return w;
  });
}

/* ---------- Stock ---------- */

export function signedPct(x: number | null | undefined, digits = 1): string {
  if (x == null) return "–";
  return `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(digits)}%`;
}

export function stockSentence(review: CallReview): string | null {
  const m = review.market;
  if (!m.available || m.reaction_return == null) return null;
  const move = (x: number) => `${x >= 0 ? "rose" : "fell"} ${Math.abs(x * 100).toFixed(1)}%`;
  let sentence = `${m.ticker ?? review.ticker} ${move(m.reaction_return)} from the last close before the call${
    m.anchor_close_date ? ` (${dateLabel(m.anchor_close_date)})` : ""
  } to the next close${m.reaction_end_date ? ` (${dateLabel(m.reaction_end_date)})` : ""}`;
  if (m.benchmark_return != null) sentence += `. Over the same day the S&P 500 (${m.benchmark ?? "SPY"}) ${move(m.benchmark_return)}`;
  return `${sentence}.`;
}

/* ---------- The bottom line ---------- */

export function takeaways(review: CallReview, h: History): Takeaway[] {
  const out: Takeaway[] = [];
  const s = review.summary;
  const r = rate(review);
  if (r != null) {
    if (h.avgRate != null && h.earlier.length) {
      const diff = r - h.avgRate;
      out.push({
        key: "rate",
        tone: Math.abs(diff) < 0.05 ? "neutral" : diff < 0 ? "bad" : "good",
        label: "Straight answers",
        title: Math.abs(diff) < 0.05 ? "About as direct as usual" : diff < 0 ? "Fewer straight answers than usual" : "More straight answers than usual",
        detail: `${pct(r)} of questions got a full answer, compared with ${pct(h.avgRate)} on ${review.company}'s ${plural(h.earlier.length, "earlier call")}.`,
      });
    } else {
      out.push({
        key: "rate",
        tone: r >= 0.5 ? "good" : "bad",
        label: "Straight answers",
        title: `${pct(r)} of questions fully answered`,
        detail: `${plural(s.answered, "question")} got a full answer, ${s.partial} a partial one, and ${s.deflected} ${s.deflected === 1 ? "was" : "were"} dodged. Add earlier calls to compare.`,
      });
    }
  }
  const topics = topicStats(review).filter((t) => t.topic !== "other" && t.partial + t.deflected > 0);
  topics.sort((a, b) => b.partial + b.deflected - (a.partial + a.deflected) || b.deflected - a.deflected);
  if (topics[0]) {
    const t = topics[0];
    out.push({
      key: "topic",
      tone: "bad",
      label: "Where they held back most",
      title: t.label,
      detail: `${t.partial + t.deflected} of ${plural(t.questions, "question")} on this weren't fully answered${t.deflected ? ` (${t.deflected} dodged)` : ""}.`,
    });
  }
  const change = notableChanges(review)[0];
  const comparable = review.exec_metrics.some((row) => row.flag !== "insufficient_history" && row.n_answers >= 2);
  if (change) {
    const role = roleChangeNote(review, change.executive);
    out.push({
      key: "change",
      tone: "neutral",
      label: "Biggest change from earlier calls",
      title: `${change.executive} ${changePhrase(change)}`,
      detail: `${metricValue(change.metric, change.value)} vs ${metricValue(change.metric, change.baseline_mean)} on earlier calls.${role ? ` ${role}` : ""}`,
    });
  } else {
    out.push({
      key: "change",
      tone: "neutral",
      label: "Biggest change from earlier calls",
      title: comparable ? "Nobody sounded unusual" : "Too new to compare",
      detail: comparable
        ? "Each executive answered about the way they usually do."
        : "We need at least 3 earlier calls with the same executives to know what's usual.",
    });
  }
  const m = review.market;
  if (m.available && m.reaction_return != null) {
    out.push({
      key: "stock",
      tone: "neutral",
      label: "Stock after the call",
      title: `${m.ticker ?? review.ticker} ${signedPct(m.reaction_return)}`,
      detail: `${m.benchmark_return != null ? `The S&P 500 moved ${signedPct(m.benchmark_return)} over the same day. ` : ""}That's what happened, not a prediction.`,
    });
  } else {
    const who = mainResponder(review);
    if (who) out.push(who);
  }
  return out;
}

/** Who fielded the questions (used when there is no stock move to show). */
function mainResponder(review: CallReview): Takeaway | null {
  const counts = new Map<string, number>();
  for (const x of review.exchanges) if (x.primary_executive) counts.set(x.primary_executive, (counts.get(x.primary_executive) ?? 0) + 1);
  const [name, n] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0] ?? [];
  if (!name || !n) return null;
  const role = review.executives.find((e) => e.name === name)?.role;
  const others = [...counts.keys()].filter((k) => k !== name);
  return {
    key: "who",
    tone: "neutral",
    label: "Who did the answering",
    title: `${name}${role ? ` (${role})` : ""} took ${n === review.exchanges.length ? "every question" : `${n} of ${review.exchanges.length} questions`}`,
    detail: others.length
      ? `${others.join(" and ")} answered the rest.`
      : "No other executive was the main responder on any question.",
  };
}

/* ---------- Can you trust it? ---------- */

export interface TrustPoint {
  key: string;
  figure: string;
  title: string;
  detail: string;
}

export function trustPoints(ev: Evaluation | undefined): TrustPoint[] {
  if (!ev?.available) return [];
  const points: TrustPoint[] = [];
  const primary = ev.primary_model ? ev.leave_one_out?.[ev.primary_model] : null;
  if (primary?.accuracy != null && ev.judges && ev.judges.length > 1) {
    points.push({
      key: "agreement",
      figure: pct(primary.accuracy),
      title: "Matches other AI models",
      detail: `${plural(ev.judges.length - 1, "other open-source model")} judged the same questions. Where they agreed with each other, our model gave the same label ${pct(primary.accuracy)} of the time.${
        ev.agreement?.all_agree_share != null
          ? ` All ${ev.judges.length} matched exactly on ${pct(ev.agreement.all_agree_share)} of questions, so close calls between “partly” and “fully” answered are common.`
          : ""
      }`,
    });
  }
  if (ev.placebo) {
    points.push({
      key: "placebo",
      figure: pct(ev.placebo.verdict_shares.answered),
      title: "Catches answers that don't fit",
      detail: `We paired each question with an answer from a different call on purpose. The model called those “answered” only ${pct(ev.placebo.verdict_shares.answered)} of the time (vs ${pct(ev.placebo.real_verdict_shares.answered)} for the real answers).`,
    });
  }
  if (ev.stability) {
    points.push({
      key: "stability",
      figure: pct(ev.stability.same_verdict_share),
      title: "Gives the same label twice",
      detail: `Asked again with extra randomness turned on, it kept the same label on ${pct(ev.stability.same_verdict_share)} of ${ev.stability.rescored} questions.`,
    });
  }
  if (ev.quote_validity) {
    const q = ev.quote_validity;
    points.push({
      key: "quotes",
      figure: `${q.quotes_verified}/${q.quotes_total}`,
      title: "Every quote is checked",
      detail: `Each quote shown as proof is searched for word for word in the transcript. ${q.quotes_verified} of ${q.quotes_total} matched. The rest are shown in grey and never count as proof.`,
    });
  }
  return points;
}

export function trustFinePrint(ev: Evaluation | undefined): string | null {
  if (!ev?.available) return null;
  const bits: string[] = [];
  if (ev.rules_vs_consensus?.accuracy != null)
    bits.push(`Simple keyword rules matched the models only ${pct(ev.rules_vs_consensus.accuracy)} of the time, which is why an AI model does the judging.`);
  if (ev.voice_baseline_alpha != null)
    bits.push(`In our earlier study, three human raters judging uncertainty in executives' voices agreed only weakly (Krippendorff's alpha ${ev.voice_baseline_alpha.toFixed(2)} on 72 clips), so calls like these are hard even for people.`);
  if (ev.agreement?.fleiss_kappa != null) bits.push(`Agreement among the three models: Fleiss' kappa ${ev.agreement.fleiss_kappa.toFixed(2)}.`);
  return bits.join(" ");
}

export function callLabel(c: { company: string; fiscal_quarter: string }): string {
  return `${c.company} ${quarterLabel(c.fiscal_quarter)}`;
}
