import { motion, useReducedMotion } from "motion/react";
import { useNavigate } from "react-router-dom";
import type { CallIndexEntry, ExecMetric, Exchange } from "../api/types";
import { metricValue, type TopicStat } from "../insights";
import { pct, quarterLabel, shorten, VERDICT_LABEL } from "../format";
import { easeOut, gentle } from "../motion/presets";

const FILL = { answered: "bg-answered", partial: "bg-partial", deflected: "bg-deflected" } as const;
const INK = { answered: "text-white", partial: "text-navy", deflected: "text-white" } as const;

export function scrollToId(id: string, reduce: boolean | null) {
  document.getElementById(id)?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
}

/** One dot per analyst question, in the order they were asked. */
export function QuestionDots({ exchanges }: { exchanges: Exchange[] }) {
  const reduce = useReducedMotion();
  return (
    <div>
      <motion.ol
        initial="hidden"
        animate="show"
        variants={{ hidden: {}, show: { transition: { staggerChildren: 0.06, delayChildren: 0.35 } } }}
        className="flex flex-wrap justify-center gap-3"
        aria-label="Each analyst question, in order"
      >
        {exchanges.map((x) => (
          <motion.li
            key={x.exchange_id}
            variants={{ hidden: { opacity: 0, scale: 0.5 }, show: { opacity: 1, scale: 1, transition: gentle } }}
          >
            <button
              onClick={() => scrollToId(x.exchange_id, reduce)}
              title={`#${x.order} ${VERDICT_LABEL[x.verdict]}: ${shorten(x.question, 140)}`}
              aria-label={`Question ${x.order}: ${VERDICT_LABEL[x.verdict]}. Jump to it.`}
              className={`group relative flex size-11 items-center justify-center rounded-full text-[13px] font-semibold tabular-nums transition-transform duration-200 hover:scale-110 sm:size-12 ${FILL[x.verdict]} ${INK[x.verdict]}`}
            >
              {x.order}
            </button>
          </motion.li>
        ))}
      </motion.ol>
      <div className="mt-5 flex flex-wrap justify-center gap-x-6 gap-y-1 text-[14px] text-ink-2">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-answered" />Answered</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-partial" />Partly answered</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-deflected" />Dodged</span>
        <span className="text-ink-3">Tap a dot to read that question.</span>
      </div>
    </div>
  );
}

/** A company's calls over time: each bar is one call, split by verdict. */
export function TrendBars({ calls, currentId, height = 180 }: { calls: CallIndexEntry[]; currentId?: string; height?: number }) {
  const navigate = useNavigate();
  const ordered = [...calls].sort((a, b) => (a.call_date < b.call_date ? -1 : 1));
  return (
    <div className="overflow-x-auto">
      <motion.div
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: "-40px" }}
        variants={{ hidden: {}, show: { transition: { staggerChildren: 0.07 } } }}
        className="flex min-w-max items-end justify-center gap-3 px-2 sm:gap-5"
        role="img"
        aria-label={ordered.map((c) => `${quarterLabel(c.fiscal_quarter)}: ${pct(c.questions ? (c.answered ?? 0) / c.questions : null)} answered`).join(", ")}
      >
        {ordered.map((c) => {
          const total = Math.max(1, c.questions);
          const share = (n: number | undefined) => `${((n ?? 0) / total) * 100}%`;
          const current = c.call_id === currentId;
          return (
            <button
              key={c.call_id}
              onClick={() => navigate(`/calls/${c.call_id}`)}
              className="group flex w-16 flex-col items-center gap-2 sm:w-20"
              title={`${quarterLabel(c.fiscal_quarter)}: ${c.answered ?? 0} answered, ${c.partial ?? 0} partly, ${c.deflected ?? 0} dodged of ${c.questions}`}
            >
              <span className={`text-[15px] font-semibold tabular-nums ${current ? "text-ink" : "text-ink-2"}`}>
                {pct(c.questions ? (c.answered ?? 0) / c.questions : null)}
              </span>
              <motion.span
                variants={{ hidden: { scaleY: 0 }, show: { scaleY: 1, transition: { duration: 0.8, ease: easeOut } } }}
                style={{ height, transformOrigin: "bottom" }}
                className={`flex w-full flex-col-reverse overflow-hidden rounded-xl ${current ? "ring-2 ring-navy ring-offset-2 ring-offset-canvas" : ""} transition-opacity group-hover:opacity-85`}
              >
                <span className="bg-answered" style={{ height: share(c.answered) }} />
                <span className="bg-partial" style={{ height: share(c.partial) }} />
                <span className="bg-deflected" style={{ height: share(c.deflected) }} />
              </motion.span>
              <span className={`text-[12px] font-medium ${current ? "text-ink" : "text-ink-2"}`}>{quarterLabel(c.fiscal_quarter)}</span>
            </button>
          );
        })}
      </motion.div>
    </div>
  );
}

/** Topics on this call: bar length = questions, split by verdict. */
export function TopicBars({ topics }: { topics: TopicStat[] }) {
  const max = Math.max(1, ...topics.map((t) => t.questions));
  return (
    <motion.ul
      initial="hidden"
      whileInView="show"
      viewport={{ once: true, margin: "-40px" }}
      variants={{ hidden: {}, show: { transition: { staggerChildren: 0.06 } } }}
      className="grid gap-4"
    >
      {topics.map((t) => {
        const held = t.partial + t.deflected;
        return (
          <motion.li key={t.topic} variants={{ hidden: { opacity: 0, y: 8 }, show: { opacity: 1, y: 0, transition: gentle } }}>
            <div className="flex items-baseline justify-between gap-4">
              <span className="text-[17px] font-semibold tracking-[-0.02em]">{t.label}</span>
              <span className="text-[14px] text-ink-2">
                {t.questions} {t.questions === 1 ? "question" : "questions"}
                {held ? ` · ${held} not fully answered` : " · all answered"}
              </span>
            </div>
            <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-fill">
              <motion.div
                variants={{ hidden: { scaleX: 0 }, show: { scaleX: 1, transition: { duration: 0.8, ease: easeOut } } }}
                className="flex h-full origin-left"
                style={{ width: `${(t.questions / max) * 100}%` }}
              >
                <span className="h-full bg-answered" style={{ width: `${(t.answered / t.questions) * 100}%` }} />
                <span className="h-full bg-partial" style={{ width: `${(t.partial / t.questions) * 100}%` }} />
                <span className="h-full bg-deflected" style={{ width: `${(t.deflected / t.questions) * 100}%` }} />
              </motion.div>
            </div>
          </motion.li>
        );
      })}
    </motion.ul>
  );
}

/** One measure for one executive: earlier calls in grey, this call in gold, average dashed. */
export function MetricHistory({ row, currentQuarter }: { row: ExecMetric; currentQuarter: string }) {
  const reduce = useReducedMotion();
  const points = [
    ...row.history.filter((p) => p.value != null).map((p) => ({ label: quarterLabel(p.fiscal_quarter), value: p.value as number, current: false })),
    ...(row.value != null ? [{ label: `${quarterLabel(currentQuarter)} (this call)`, value: row.value, current: true }] : []),
  ];
  if (!points.length) return null;
  const max = Math.max(...points.map((p) => p.value), row.baseline_mean ?? 0) || 1;
  const h = 72;
  return (
    <div className="flex items-end gap-1.5" role="img" aria-label={points.map((p) => `${p.label}: ${metricValue(row.metric, p.value)}`).join(", ")}>
      <div className="relative flex items-end gap-1.5" style={{ height: h }}>
        {row.baseline_mean != null && (
          <span
            aria-hidden
            className="pointer-events-none absolute inset-x-0 border-t border-dashed border-ink-3/70"
            style={{ bottom: (row.baseline_mean / max) * h }}
          />
        )}
        {points.map((p, i) => (
          <motion.span
            key={i}
            title={`${p.label}: ${metricValue(row.metric, p.value)}`}
            initial={reduce ? false : { scaleY: 0 }}
            whileInView={{ scaleY: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6, ease: easeOut, delay: i * 0.04 }}
            className={`w-3.5 origin-bottom rounded-t-[4px] ${p.current ? "bg-gold" : "bg-hairline"}`}
            style={{ height: Math.max(3, (p.value / max) * h) }}
          />
        ))}
      </div>
    </div>
  );
}

/** A small, non-interactive version of TrendBars for cards (safe inside a link). */
export function MiniTrend({ calls, height = 56, dark = false }: { calls: CallIndexEntry[]; height?: number; dark?: boolean }) {
  const ordered = [...calls].sort((a, b) => (a.call_date < b.call_date ? -1 : 1)).slice(-12);
  return (
    <motion.div
      initial="hidden"
      whileInView="show"
      viewport={{ once: true }}
      variants={{ hidden: {}, show: { transition: { staggerChildren: 0.05 } } }}
      className="flex items-end gap-1.5"
      style={{ height }}
      role="img"
      aria-label={`Share of questions fully answered on each call: ${ordered
        .map((c) => `${quarterLabel(c.fiscal_quarter)} ${pct(c.questions ? (c.answered ?? 0) / c.questions : null)}`)
        .join(", ")}`}
    >
      {ordered.map((c) => {
        const total = Math.max(1, c.questions);
        return (
          <motion.span
            key={c.call_id}
            variants={{ hidden: { scaleY: 0 }, show: { scaleY: 1, transition: { duration: 0.7, ease: easeOut } } }}
            className={`flex h-full w-3 origin-bottom flex-col-reverse overflow-hidden rounded-[4px] ${dark ? "bg-white/10" : "bg-fill"}`}
          >
            <span className="bg-answered" style={{ height: `${((c.answered ?? 0) / total) * 100}%` }} />
            <span className="bg-partial" style={{ height: `${((c.partial ?? 0) / total) * 100}%` }} />
            <span className="bg-deflected" style={{ height: `${((c.deflected ?? 0) / total) * 100}%` }} />
          </motion.span>
        );
      })}
    </motion.div>
  );
}

export function VerdictLegend({ dark = false, note }: { dark?: boolean; note?: string }) {
  return (
    <div className={`flex flex-wrap items-center gap-x-6 gap-y-1 text-[13px] ${dark ? "text-white/75" : "text-ink-2"}`}>
      <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-answered" />Answered</span>
      <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-partial" />Partly answered</span>
      <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-deflected" />Dodged</span>
      {note && <span className={dark ? "text-white/55" : "text-ink-3"}>{note}</span>}
    </div>
  );
}
