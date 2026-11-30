import { AnimatePresence, motion, useInView } from "motion/react";
import { useRef, useState } from "react";
import { useNotes } from "../api/client";
import type { Comparison, MeasureFlag } from "../api/types";
import { easeOut, gentle } from "../motion/presets";

export const FLAG_CHIP: Record<MeasureFlag, { label: string; className: string }> = {
  unusual: { label: "Big change", className: "bg-navy text-white" },
  notable: { label: "Some change", className: "bg-gold-tint text-gold-dark" },
  typical: { label: "Usual", className: "bg-fill text-ink-2" },
  too_new: { label: "No history yet", className: "bg-fill text-ink-3" },
};

const DOT: Record<MeasureFlag, string> = {
  unusual: "bg-navy",
  notable: "bg-gold",
  typical: "bg-ink-3",
  too_new: "bg-hairline",
};

export function SampleChip({ label = "Sample" }: { label?: string }) {
  return (
    <span
      title="Placeholder value until the real data is loaded"
      className="inline-flex items-center rounded-full border border-dashed border-ink-3/60 px-1.5 py-px text-[10px] font-semibold uppercase tracking-[0.04em] text-ink-3"
    >
      {label}
    </span>
  );
}

function GroupTag({ c }: { c: Comparison }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={`rounded-full px-1.5 py-px text-[10px] font-semibold uppercase tracking-[0.04em] ${c.group === "voice" ? "bg-[#eef3f9] text-navy" : "bg-fill text-ink-2"}`}>
        {c.group === "voice" ? "Voice" : "Words"}
      </span>
      {c.source === "sample" && <SampleChip />}
    </span>
  );
}

/** Where this answer sits against the speaker's usual: grey band = usual range, tick = average, dot = this answer. */
export function RangeBar({ c }: { c: Comparison }) {
  if (c.usual == null) return null;
  const points = [c.value, c.usual, c.low, c.high, c.min, c.max].filter((v): v is number => v != null && Number.isFinite(v));
  const lo = Math.min(...points);
  const hi = Math.max(...points);
  const pad = (hi - lo) * 0.08 || Math.abs(c.usual) * 0.1 || 1;
  const a = lo - pad;
  const b = hi + pad;
  const pos = (v: number) => ((v - a) / (b - a)) * 100;
  return (
    <div className="relative mt-2.5 h-5" role="img" aria-label={`This answer ${c.value_text}; usual ${c.usual_text}`}>
      <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-fill" />
      {c.low != null && c.high != null && (
        <div
          className="absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-hairline"
          style={{ left: `${pos(c.low)}%`, width: `${Math.max(1, pos(c.high) - pos(c.low))}%` }}
        />
      )}
      <div className="absolute top-1/2 h-3.5 w-0.5 -translate-y-1/2 rounded-full bg-navy/50" style={{ left: `${pos(c.usual)}%` }} />
      <motion.div
        className="absolute inset-y-0 left-0 w-full"
        initial={{ x: `${pos(c.usual)}%` }}
        whileInView={{ x: `${pos(c.value)}%` }}
        viewport={{ once: true, margin: "-20px" }}
        transition={{ ...gentle, delay: 0.1 }}
      >
        <span className={`absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-[3px] ring-surface ${DOT[c.flag]}`} />
      </motion.div>
    </div>
  );
}

function Row({ c, rank, note, fromModel, subject }: { c: Comparison; rank: number; note: string; fromModel: boolean; subject: string }) {
  const chip = FLAG_CHIP[c.flag];
  return (
    <motion.li
      layout="position"
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: easeOut }}
      className="grid grid-cols-[26px_1fr] gap-3 border-t border-hairline/60 py-3.5 first:border-t-0"
    >
      <span className="pt-0.5 text-[13px] font-semibold tabular-nums text-ink-3">{rank}</span>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
          <p className="flex flex-wrap items-center gap-2 text-[15px] font-semibold tracking-[-0.01em]" title={`${c.help}. Source: ${c.origin}.`}>
            {c.name}
            <GroupTag c={c} />
          </p>
          <span className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${chip.className}`}>{chip.label}</span>
        </div>
        <AnimatePresence mode="wait" initial={false}>
          <motion.p
            key={note}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.25 }}
            className="mt-1 text-[15px] leading-[1.45] text-ink"
          >
            {note}
            {fromModel && <span className="ml-1.5 align-middle text-[10px] font-semibold uppercase tracking-[0.05em] text-gold-dark">Llama</span>}
          </motion.p>
        </AnimatePresence>
        <RangeBar c={c} />
        <p className="mt-1 text-[12px] text-ink-3">
          {subject} {c.value_text} {"·"} usual {c.usual_text}
          {c.metric === "deflection_rate"
            ? c.calls_prior
              ? ` · from ${c.calls_prior} earlier calls`
              : ""
            : c.n_prior
              ? ` · from ${c.n_prior} earlier answers on ${c.calls_prior} ${c.calls_prior === 1 ? "call" : "calls"}`
              : ""}
        </p>
      </div>
    </motion.li>
  );
}

/**
 * Every measure for one answer (or executive), ranked by how far it moved from their usual.
 * Notes from the local Llama model load when the list scrolls into view; template notes show until then.
 */
export default function MeasureList({
  ticker,
  callId,
  scope,
  measures,
  initial = 3,
  title,
  subject = "This answer",
}: {
  ticker: string;
  callId: string;
  scope: string;
  measures: Comparison[];
  initial?: number;
  title: string;
  subject?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "200px" });
  const notes = useNotes(ticker, callId, scope, inView && measures.length > 0);
  const [all, setAll] = useState(false);
  const fromModel = Boolean(notes.data && notes.data.status !== "template");
  const shown = all ? measures : measures.slice(0, initial);
  if (!measures.length) return null;
  return (
    <div ref={ref} className="rounded-[18px] bg-canvas/80 px-4 pb-2 pt-3.5 ring-1 ring-hairline/50 sm:px-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-[12px] font-semibold uppercase tracking-[0.04em] text-ink-3">{title}</p>
        <span className="text-[11px] font-medium text-ink-3">
          {notes.isFetching ? "Llama is writing the notes…" : fromModel ? `Notes by ${notes.data?.model ?? "Llama"}, run locally` : "Plain notes"}
        </span>
      </div>
      <ol className="mt-1">
        {shown.map((c, i) => {
          const note = notes.data?.notes[c.metric] ?? c.note;
          return <Row key={c.metric} c={c} rank={i + 1} note={note} fromModel={fromModel && note !== c.note} subject={subject} />;
        })}
      </ol>
      {measures.length > initial && (
        <button onClick={() => setAll((v) => !v)} aria-expanded={all} className="mb-2 mt-1 text-[14px] font-semibold text-gold-dark hover:underline">
          {all ? "Show only the top 3" : `Show all ${measures.length} measures, biggest change first`}
        </button>
      )}
    </div>
  );
}
