// Plain-English sentences for the trader brief. Templates only: every sentence comes from the numbers on the page.
import type { Brief, BriefExchange, Guidance, Summary, Verdict } from "./api/types";
import { pct, plural, TOPIC_LABEL } from "./format";

export function headline(s: Summary): string {
  if (!s.questions) return "No analyst questions were found on this call.";
  if (s.answered === s.questions) return `Management fully answered all ${s.questions} questions.`;
  if (s.answered === 0) return `Management didn't fully answer any of the ${s.questions} questions.`;
  return `Management fully answered ${s.answered} of ${s.questions} questions.`;
}

export function usualRate(b: Brief): number | null {
  const q = b.history.reduce((n, c) => n + c.questions, 0);
  return q ? b.history.reduce((n, c) => n + c.answered, 0) / q : null;
}

export function rate(s: Summary): number | null {
  return s.questions ? s.answered / s.questions : null;
}

export function subhead(b: Brief): string {
  const s = b.summary;
  const bits: string[] = [];
  if (s.deflected) bits.push(`${s.deflected} ${s.deflected === 1 ? "was" : "were"} dodged`);
  if (s.partial) bits.push(`${s.partial} ${s.partial === 1 ? "was" : "were"} only partly answered`);
  let sentence = bits.length ? `${bits.join(" and ")}.` : "";
  sentence = sentence.charAt(0).toUpperCase() + sentence.slice(1);
  const usual = usualRate(b);
  const r = rate(s);
  if (usual != null && r != null) {
    const diff = r - usual;
    const compare = Math.abs(diff) < 0.05 ? "about the same as usual" : diff < 0 ? "fewer full answers than usual" : "more full answers than usual";
    sentence += ` That's ${compare} for ${b.company.name} (${pct(usual)} on ${plural(b.history.length, "earlier call")}).`;
  }
  return sentence.trim();
}

export interface TopicStat {
  topic: string;
  label: string;
  questions: number;
  answered: number;
  partial: number;
  deflected: number;
}

export function topicStats(exchanges: BriefExchange[]): TopicStat[] {
  const stats = new Map<string, TopicStat>();
  for (const x of exchanges) {
    for (const topic of x.topics) {
      if (topic === "other") continue;
      const stat = stats.get(topic) ?? { topic, label: TOPIC_LABEL[topic] ?? topic, questions: 0, answered: 0, partial: 0, deflected: 0 };
      stat.questions += 1;
      stat[x.verdict as Verdict] += 1;
      stats.set(topic, stat);
    }
  }
  return [...stats.values()].sort((a, b) => b.questions - a.questions || b.deflected - a.deflected);
}

export function topicSentence(stats: TopicStat[]): string {
  if (!stats.length) return "These questions didn't match our topic list.";
  const top = stats[0];
  const held = [...stats].sort((a, b) => b.partial + b.deflected - (a.partial + a.deflected) || b.deflected - a.deflected)[0];
  let sentence = `Analysts asked most about ${top.label.toLowerCase()} (${plural(top.questions, "question")}).`;
  if (held && held.partial + held.deflected > 0)
    sentence +=
      held.topic === top.topic
        ? ` That's also where management held back most: ${held.partial + held.deflected} of ${held.questions} not fully answered.`
        : ` Management held back most on ${held.label.toLowerCase()}: ${held.partial + held.deflected} of ${held.questions} not fully answered.`;
  return sentence;
}

export function roleChangeNote(warnings: string[], name: string): string | null {
  const warning = warnings.find((w) => w.startsWith(`${name}'s role changed`));
  if (!warning) return null;
  const match = /\((\S.*?) before, (.*?) now:/.exec(warning);
  return match ? `${name} moved from ${match[1]} to ${match[2]} on this call.` : `${name}'s role changed on this call.`;
}

export function plainWarnings(warnings: string[]): string[] {
  return warnings.map((w) => {
    const role = /^(.*?)'s role changed/.exec(w);
    return role ? `${roleChangeNote(warnings, role[1])} Keep that in mind when comparing with earlier calls.` : w;
  });
}

const STATUS_WORD: Record<string, string> = { raised: "Raised", lowered: "Lowered", maintained: "Kept", range_changed: "Changed" };

export function guidanceTitle(g: Guidance): string {
  const metric = g.metric ?? "guidance";
  const lowered = /^[A-Z][a-z]/.test(metric) ? metric.charAt(0).toLowerCase() + metric.slice(1) : metric;
  return `${STATUS_WORD[g.status ?? ""] ?? "Updated"} ${lowered}`;
}

export function guidanceFigure(g: Guidance): string | null {
  const percent = (g.unit ?? "").startsWith("%") ? "%" : "";
  if (g.prior && g.current && g.prior !== g.current) return `${g.prior}${percent} → ${g.current}${percent}`;
  if (g.current) return `${g.current}${percent}`;
  return null;
}
