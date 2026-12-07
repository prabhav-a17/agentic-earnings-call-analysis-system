import { AnimatePresence, motion } from "motion/react";
import { Fragment, useId } from "react";
import type { Evidence, Exchange, Turn } from "../api/types";
import { modelLabel, TOPIC_LABEL, TYPE_LABEL, VERDICT_LABEL, wordCount } from "../format";
import { easeOut, snappy } from "../motion/presets";
import { VerdictChip, VerdictDot } from "./primitives";
import SpeakerName, { type Person, shownFor } from "./SpeakerName";

/** Lets the reader name who is speaking on a podcast-sourced call. */
export interface Labeler {
  people: Person[];
  save: (turns: number[], name: string | null) => Promise<unknown>;
}

const ACCENT = { answered: "bg-answered", partial: "bg-partial", deflected: "bg-deflected" };

/** One answer turn with its verified evidence spans highlighted in place. */
function HighlightedTurn({ turn, index, evidence, labeler }: { turn: Turn; index: number; evidence: Evidence[]; labeler?: Labeler }) {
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
    <p className="text-[15px] leading-[1.65] text-ink">
      <SpeakerName
        name={turn.speaker}
        title={turn.title}
        shown={shownFor(turn.speaker, turn.speaker_basis)}
        note={turn.speaker_note}
        people={labeler?.people ?? []}
        editable={Boolean(labeler)}
        labeled={turn.speaker_basis === "user"}
        onPick={labeler ? (name) => labeler.save([index], name) : undefined}
      />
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
    <figure className={`rounded-2xl px-4 py-3 ${evidence.verified ? "bg-gold-tint/60" : "bg-fill"}`}>
      <blockquote className={`text-[15px] leading-[1.55] ${evidence.verified ? "text-ink" : "text-ink-3"}`}>
        {"“"}
        {evidence.quote}
        {"”"}
      </blockquote>
      <figcaption className="mt-1 text-[12px] font-medium text-ink-2">
        {evidence.verified ? `${speaker ?? "Management"}, word for word from the transcript` : "Couldn't be found word for word in the transcript, so it isn't used as proof"}
      </figcaption>
    </figure>
  );
}

function Label({ children }: { children: React.ReactNode }) {
  return <p className="text-[12px] font-semibold uppercase tracking-[0.04em] text-ink-3">{children}</p>;
}

export default function ExchangeCard({
  exchange,
  roles,
  expanded,
  onToggle,
  extra,
  labeler,
}: {
  exchange: Exchange;
  roles: Record<string, string | null>;
  expanded: boolean;
  onToggle: () => void;
  extra?: React.ReactNode;
  labeler?: Labeler;
}) {
  const panelId = useId();
  const x = exchange;
  const firstVerified = x.evidence.find((e) => e.verified);
  const speakerFor = (e: Evidence) => {
    const turn = e.part_index != null ? x.answer_turns[e.part_index] : undefined;
    if (!turn) return undefined;
    const shown = shownFor(turn.speaker, turn.speaker_basis);
    return shown === "unknown" ? "Management" : shown === "guess" ? `${turn.speaker} (best guess)` : turn.speaker;
  };
  // Each person who answered, with how their name is known (the least certain of their turns).
  const rank = { unknown: 0, guess: 1, user: 2, named: 3, transcript: 4 } as const;
  const speakers = x.executives.map((name) => {
    const turns = x.answer_turns.map((t, i) => ({ t, i })).filter(({ t }) => t.speaker === name);
    const shown = turns.map(({ t }) => shownFor(t.speaker, t.speaker_basis)).sort((a, b) => rank[a] - rank[b])[0] ?? "transcript";
    const noted = turns.find(({ t }) => shownFor(t.speaker, t.speaker_basis) === shown)?.t;
    return { name, shown, note: noted?.speaker_note, labeled: turns.some(({ t }) => t.speaker_basis === "user"), turns: turns.map(({ i }) => i) };
  });
  const answerWords = x.answer_turns.reduce((n, t) => n + wordCount(t.text), 0);

  return (
    <motion.article
      layout
      id={x.exchange_id}
      transition={snappy}
      className="relative scroll-mt-32 rounded-[var(--radius-card)] border border-hairline/60 bg-surface"
    >
      {/* the card itself doesn't clip, so the "Who is this?" panel can open past its edge */}
      <span aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]">
        <span className={`absolute inset-y-0 left-0 w-1 ${ACCENT[x.verdict]}`} />
      </span>
      <div className="px-6 pb-6 pt-5 sm:px-8">
        <motion.div layout="position" className="flex items-start justify-between gap-4">
          <p className="text-[14px] text-ink-2">
            <span className="mr-2 font-semibold tabular-nums text-gold-dark">#{x.order}</span>
            <span className="font-semibold text-ink">{x.analyst ?? "An analyst"}</span>
            {x.firm ? <span> ({x.firm})</span> : null}
            <span> asked </span>
            {speakers.length === 0 && <span className="font-medium text-ink">management</span>}
            {speakers.map((s, i) => (
              <Fragment key={s.name}>
                {i > 0 && <span> and </span>}
                <SpeakerName
                  name={s.name}
                  title={roles[s.name]}
                  shown={s.shown}
                  note={s.note}
                  people={labeler?.people ?? []}
                  editable={Boolean(labeler)}
                  labeled={s.labeled}
                  onPick={labeler ? (name) => labeler.save(s.turns, name) : undefined}
                  size="sm"
                />
              </Fragment>
            ))}
          </p>
          <div className="flex shrink-0 items-center gap-2">
            {x.scorer.method === "rules_fallback" && (
              <span title={x.scorer.note ?? "Judged by keyword rules"} className="rounded-full bg-fill px-2 py-0.5 text-[11px] font-semibold text-ink-2">
                Rules
              </span>
            )}
            <VerdictChip verdict={x.verdict} />
          </div>
        </motion.div>

        <motion.div layout="position" className="mt-4">
          <Label>In short, they asked</Label>
          {x.sub_questions.length > 1 ? (
            <ul className="mt-2 space-y-1.5">
              {x.sub_questions.map((q, i) => (
                <li key={i} className="flex items-baseline gap-2.5 text-[17px] font-medium leading-[1.4] tracking-[-0.015em]">
                  <VerdictDot verdict={q.verdict} />
                  <span>
                    {q.question} <span className="text-[14px] font-normal text-ink-3">{VERDICT_LABEL[q.verdict].toLowerCase()}</span>
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-[19px] font-medium leading-[1.4] tracking-[-0.018em]">{x.sub_questions[0]?.question ?? x.question}</p>
          )}
        </motion.div>

        <motion.div layout="position" className="mt-4">
          <Label>What happened</Label>
          <p className="mt-1.5 text-[16px] leading-[1.5] text-ink">{x.reason}</p>
          {x.verdict !== "answered" && x.deflection_types.length > 0 && (
            <div className="mt-2.5 flex flex-wrap gap-2">
              {x.deflection_types.map((t) => (
                <span key={t} className="rounded-full bg-deflected-tint px-2.5 py-1 text-[12px] font-semibold text-deflected-ink">
                  {TYPE_LABEL[t] ?? t}
                </span>
              ))}
            </div>
          )}
        </motion.div>

        {firstVerified && (
          <motion.div layout="position" className="mt-4">
            <Label>Proof</Label>
            <div className="mt-2">
              <Quote evidence={firstVerified} speaker={speakerFor(firstVerified)} />
            </div>
          </motion.div>
        )}

        {extra && (
          <motion.div layout="position" className="mt-5">
            {extra}
          </motion.div>
        )}

        <motion.button
          layout="position"
          onClick={onToggle}
          aria-expanded={expanded}
          aria-controls={panelId}
          className="mt-4 inline-flex items-center gap-1.5 rounded-full text-[14px] font-semibold text-gold-dark hover:underline"
        >
          {expanded ? "Hide the full question and answer" : `Read the full question and answer (${answerWords} words)`}
          <motion.svg animate={{ rotate: expanded ? 180 : 0 }} transition={snappy} viewBox="0 0 12 12" className="size-3" aria-hidden>
            <path d="M2 4l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
          </motion.svg>
        </motion.button>
      </div>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            id={panelId}
            key="details"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1, transition: { duration: 0.3, ease: easeOut, delay: 0.05 } }}
            exit={{ opacity: 0, transition: { duration: 0.15 } }}
            className="rounded-b-[var(--radius-card)] border-t border-hairline/60 bg-canvas/60 px-6 pb-7 pt-6 sm:px-8"
          >
            <Label>The analyst's full question</Label>
            <p className="mt-2 text-[15px] leading-[1.65] text-ink">{x.question}</p>
            <div className="mt-6">
              <Label>Management's full answer (the proof is highlighted)</Label>
              <div className="mt-2 space-y-3">
                {x.answer_turns.map((turn, i) => (
                  <HighlightedTurn key={i} turn={turn} index={i} evidence={x.evidence} labeler={labeler} />
                ))}
              </div>
            </div>
            {x.evidence.length > 1 && (
              <div className="mt-6">
                <Label>All the quotes used as proof</Label>
                <div className="mt-2 grid gap-2">
                  {x.evidence.map((e, i) => (
                    <Quote key={i} evidence={e} speaker={speakerFor(e)} />
                  ))}
                </div>
              </div>
            )}
            {x.topics.length > 0 && (
              <div className="mt-6 flex flex-wrap items-center gap-2">
                <span className="text-[12px] font-semibold uppercase tracking-[0.04em] text-ink-3">Topics</span>
                {x.topics.map((t) => (
                  <span key={t} className="rounded-full bg-fill px-2.5 py-1 text-[12px] font-medium text-ink-2">
                    {TOPIC_LABEL[t] ?? t}
                  </span>
                ))}
              </div>
            )}
            <p className="mt-6 text-[12px] leading-relaxed text-ink-3">
              {x.scorer.method === "llm"
                ? `Judged by ${modelLabel(x.scorer.model)} (open source, on this computer)${x.scorer.attempts > 1 ? "; a quote was re-checked" : ""}. Simple keyword rules alone would have said “${VERDICT_LABEL[x.rules.verdict].toLowerCase()}”.`
                : `Judged by simple keyword rules because the AI model wasn't running. ${x.scorer.note ?? ""}`}
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.article>
  );
}
