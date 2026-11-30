import { AnimatePresence, motion } from "motion/react";
import { Fragment, useId } from "react";
import type { Evidence, Exchange, Turn } from "../api/types";
import { modelLabel, TOPIC_LABEL, TYPE_LABEL, VERDICT_LABEL, wordCount } from "../format";
import { easeOut, snappy } from "../motion/presets";
import { VerdictChip, VerdictDot } from "./primitives";

const ACCENT = { answered: "bg-answered", partial: "bg-partial", deflected: "bg-deflected" };

/** Render one answer turn with its verified evidence spans highlighted. */
function HighlightedTurn({ turn, index, evidence }: { turn: Turn; index: number; evidence: Evidence[] }) {
  const spans = evidence
    .filter((e) => e.verified && e.part_index === index && e.char_start != null && e.char_end != null)
    .sort((a, b) => (a.char_start ?? 0) - (b.char_start ?? 0));
  const pieces: { text: string; mark: boolean }[] = [];
  let cursor = 0;
  for (const span of spans) {
    const start = span.char_start ?? 0;
    const end = span.char_end ?? 0;
    if (start < cursor) continue;
    pieces.push({ text: turn.text.slice(cursor, start), mark: false });
    pieces.push({ text: turn.text.slice(start, end), mark: true });
    cursor = end;
  }
  pieces.push({ text: turn.text.slice(cursor), mark: false });
  return (
    <p className="text-[15px] leading-[1.6] text-ink">
      <span className="font-semibold">{turn.speaker}</span>
      {turn.title ? <span className="text-ink-2"> ({turn.title})</span> : null}
      <span className="text-ink-2">: </span>
      {pieces.map((piece, i) =>
        piece.mark ? (
          <mark key={i} className="evidence">
            {piece.text}
          </mark>
        ) : (
          <Fragment key={i}>{piece.text}</Fragment>
        ),
      )}
    </p>
  );
}

function Quote({ evidence, speaker }: { evidence: Evidence; speaker?: string }) {
  return (
    <figure
      className={`rounded-2xl px-4 py-3 ${evidence.verified ? "bg-gold-tint/60" : "bg-fill"}`}
      title={evidence.verified ? "Found word for word in the transcript" : "Not found word for word in the transcript"}
    >
      <blockquote className={`text-[15px] leading-[1.5] ${evidence.verified ? "text-ink" : "text-ink-3"}`}>
        {"“"}
        {evidence.quote}
        {"”"}
      </blockquote>
      <figcaption className="mt-1 text-[12px] font-medium text-ink-2">
        {evidence.verified ? speaker : "Not found word for word in the transcript, so it isn't used as proof"}
      </figcaption>
    </figure>
  );
}

export default function ExchangeCard({
  exchange,
  roles,
  expanded,
  onToggle,
}: {
  exchange: Exchange;
  roles: Record<string, string | null>;
  expanded: boolean;
  onToggle: () => void;
}) {
  const panelId = useId();
  const x = exchange;
  const firstVerified = x.evidence.find((e) => e.verified);
  const speakerFor = (e: Evidence) => (e.part_index != null ? x.answer_turns[e.part_index]?.speaker : undefined);
  const executives = x.executives.map((name) => (roles[name] ? `${name} (${roles[name]})` : name)).join(", ");
  const answerWords = x.answer_turns.reduce((n, t) => n + wordCount(t.text), 0);

  return (
    <motion.article
      layout
      transition={snappy}
      className="relative overflow-hidden rounded-[var(--radius-card)] border border-hairline/60 bg-surface"
    >
      <span aria-hidden className={`absolute inset-y-0 left-0 w-1 ${ACCENT[x.verdict]}`} />
      <button
        onClick={onToggle}
        aria-expanded={expanded}
        aria-controls={panelId}
        className="block w-full px-6 pb-5 pt-5 text-left sm:px-8"
      >
        <motion.div layout="position" className="flex items-start justify-between gap-4">
          <div className="min-w-0">
            <p className="text-[13px] text-ink-2">
              <span className="font-semibold tabular-nums text-gold-dark">#{x.order}</span>
              <span className="mx-2 text-hairline">|</span>
              <span className="font-semibold text-ink">{x.analyst ?? "Analyst"}</span>
              {x.firm ? <span> {"·"} {x.firm}</span> : null}
              <span className="text-ink-3"> {"→"} </span>
              {executives}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {x.scorer.method === "rules_fallback" && (
              <span title={x.scorer.note ?? "Keyword rules fallback"} className="rounded-full bg-fill px-2 py-0.5 text-[11px] font-semibold text-ink-2">
                Rules
              </span>
            )}
            <VerdictChip verdict={x.verdict} />
          </div>
        </motion.div>
        <motion.p
          layout="position"
          className={`mt-3 text-[19px] font-medium leading-[1.4] tracking-[-0.018em] ${expanded ? "" : "line-clamp-2"}`}
        >
          {x.question}
        </motion.p>
        <motion.p layout="position" className="mt-3 text-[15px] leading-[1.5] text-ink-2">
          <span className="font-semibold text-gold-dark">Why: </span>
          {x.reason}
        </motion.p>
        {!expanded && firstVerified && (
          <motion.div layout="position" className="mt-4">
            <Quote evidence={firstVerified} speaker={speakerFor(firstVerified)} />
          </motion.div>
        )}
        <motion.span layout="position" className="mt-4 inline-flex items-center gap-1.5 text-[14px] font-semibold text-gold-dark">
          {expanded ? "Hide the full answer" : `Show the full answer (${answerWords} words)`}
          <motion.svg
            animate={{ rotate: expanded ? 180 : 0 }}
            transition={snappy}
            viewBox="0 0 12 12"
            className="size-3"
            aria-hidden
          >
            <path d="M2 4l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
          </motion.svg>
        </motion.span>
      </button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            id={panelId}
            key="details"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1, transition: { duration: 0.3, ease: easeOut, delay: 0.05 } }}
            exit={{ opacity: 0, transition: { duration: 0.15 } }}
            className="border-t border-hairline/60 px-6 pb-7 pt-6 sm:px-8"
          >
            {x.sub_questions.length > 1 && (
              <section>
                <h4 className="text-[13px] font-semibold text-ink-2">The parts of the question</h4>
                <ul className="mt-2 space-y-1.5">
                  {x.sub_questions.map((q, i) => (
                    <li key={i} className="flex items-baseline gap-2.5 text-[15px]">
                      <VerdictDot verdict={q.verdict} />
                      <span>
                        {q.question} <span className="text-ink-3">({VERDICT_LABEL[q.verdict].toLowerCase()})</span>
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            )}
            {(x.deflection_types.length > 0 || x.topics.length > 0) && (
              <div className="mt-5 flex flex-wrap gap-2">
                {x.deflection_types.map((t) => (
                  <span key={t} className="rounded-full bg-deflected-tint px-2.5 py-1 text-[12px] font-semibold text-deflected-ink">
                    {TYPE_LABEL[t] ?? t}
                  </span>
                ))}
                {x.topics.map((t) => (
                  <span key={t} className="rounded-full bg-fill px-2.5 py-1 text-[12px] font-medium text-ink-2">
                    {TOPIC_LABEL[t] ?? t}
                  </span>
                ))}
              </div>
            )}
            <section className="mt-6">
              <h4 className="text-[13px] font-semibold text-ink-2">The evidence</h4>
              <div className="mt-2 grid gap-2">
                {x.evidence.map((e, i) => (
                  <Quote key={i} evidence={e} speaker={speakerFor(e)} />
                ))}
              </div>
            </section>
            <section className="mt-6">
              <h4 className="text-[13px] font-semibold text-ink-2">The full answer, with the evidence highlighted</h4>
              <div className="mt-2 space-y-3">
                {x.answer_turns.map((turn, i) => (
                  <HighlightedTurn key={i} turn={turn} index={i} evidence={x.evidence} />
                ))}
              </div>
            </section>
            <p className="mt-6 text-[12px] text-ink-3">
              {x.scorer.method === "llm"
                ? `Judged by ${modelLabel(x.scorer.model)} with prompt ${x.scorer.prompt_version}${
                    x.scorer.attempts > 1 ? `, ${x.scorer.attempts} attempts (a quote was re-checked)` : ""
                  }. Keyword rules alone would say: ${VERDICT_LABEL[x.rules.verdict].toLowerCase()}.`
                : `Judged by the keyword rules (fallback). ${x.scorer.note ?? ""}`}
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.article>
  );
}
