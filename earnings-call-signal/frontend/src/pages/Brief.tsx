import { AnimatePresence, motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { ApiError, useBrief, useBriefStatus, useNotes } from "../api/client";
import type { Brief, BriefExchange, DataKind, FinancialRow, Verdict } from "../api/types";
import { QuestionDots, scrollToId, TopicBars, VerdictLegend } from "../components/Charts";
import ExchangeCard from "../components/ExchangeCard";
import LocalNav from "../components/LocalNav";
import MeasureList, { SampleChip } from "../components/MeasureList";
import TickerSearch from "../components/TickerSearch";
import TrustGrid from "../components/TrustGrid";
import { Button, PillLink, Skeleton, StateCard, VerdictChip } from "../components/primitives";
import { dateLabel, modelLabel, money, pct, periodLabel, plural, quarterLabel, shorten, VERDICT_LABEL, VERDICT_MEANING } from "../format";
import {
  guidanceFigure,
  guidanceTitle,
  headline,
  plainWarnings,
  rate,
  roleChangeNote,
  subhead,
  topicSentence,
  topicStats,
  usualRate,
} from "../briefInsights";
import { gentle, reveal, snappy, stagger } from "../motion/presets";

const SECTIONS = [
  { id: "summary", label: "Summary" },
  { id: "start", label: "Start here" },
  { id: "questions", label: "Q&A" },
  { id: "people", label: "People" },
  { id: "topics", label: "Topics" },
  { id: "numbers", label: "Numbers" },
  { id: "trust", label: "Trust" },
];

/* ---------- layout ---------- */

function Section({
  id,
  eyebrow,
  title,
  intro,
  sample,
  children,
}: {
  id: string;
  eyebrow: string;
  title: string;
  intro?: ReactNode;
  sample?: boolean;
  children: ReactNode;
}) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="mx-auto max-w-[1080px] scroll-mt-28 px-6 pt-28">
      <motion.div variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-80px" }}>
        <motion.p variants={reveal} className="text-eyebrow flex items-center gap-2">
          {eyebrow}
          {sample && <SampleChip label="Sample data" />}
        </motion.p>
        <motion.h2 variants={reveal} id={`${id}-title`} className="text-display mt-2 max-w-[24ch] text-balance">
          {title}
        </motion.h2>
        {intro && (
          <motion.div variants={reveal} className="mt-4 max-w-[700px] text-[19px] leading-[1.45] text-ink-2">
            {intro}
          </motion.div>
        )}
      </motion.div>
      <div className="mt-10">{children}</div>
    </section>
  );
}

function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-[var(--radius-card)] bg-surface ring-1 ring-hairline/60 ${className}`}>{children}</div>;
}

/* ---------- 1. Summary ---------- */

function SampleBanner({ brief }: { brief: Brief }) {
  return (
    <div className="border-b border-hairline/60 bg-gold-tint/60">
      <div className="mx-auto flex max-w-[1080px] flex-wrap items-center justify-between gap-3 px-6 py-3 text-[14px]">
        <p className="text-ink">
          <span className="font-semibold">Sample data.</span> {brief.company.name} hasn't been analyzed yet, so the call, answers and measures below are
          placeholders that show what this page will look like.{brief.financials.available ? " The SEC figures are real." : ""}
        </p>
        <Link
          to={`/analyze?ticker=${encodeURIComponent(brief.ticker)}&company=${encodeURIComponent(brief.company.name)}`}
          className="shrink-0 font-semibold text-gold-dark hover:underline"
        >
          Analyze a real {brief.ticker} call {"›"}
        </Link>
      </div>
    </div>
  );
}

function CallPicker({ brief, onCall }: { brief: Brief; onCall: (id: string) => void }) {
  const label = (c: Brief["calls"][number]) => `${quarterLabel(c.fiscal_quarter)} call${c.call_date ? ` · ${dateLabel(c.call_date)}` : ""}`;
  if (brief.calls.length < 2)
    return <span className="text-[14px] text-ink-2">{label(brief.calls[0] ?? { ...brief.call, questions: 0, answered: 0, partial: 0, deflected: 0 })}</span>;
  return (
    <label className="relative inline-flex items-center">
      <span className="sr-only">Choose a call</span>
      <select
        value={brief.call.call_id}
        onChange={(event) => onCall(event.target.value)}
        className="appearance-none rounded-full bg-surface py-1.5 pl-4 pr-9 text-[14px] font-semibold text-ink ring-1 ring-hairline/70 hover:bg-fill focus:outline-none focus:ring-2 focus:ring-gold/60"
      >
        {[...brief.calls].reverse().map((c) => (
          <option key={c.call_id} value={c.call_id}>
            {label(c)}
          </option>
        ))}
      </select>
      <svg viewBox="0 0 12 12" className="pointer-events-none absolute right-3.5 size-3 text-ink-2" aria-hidden>
        <path d="M2 4l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </label>
  );
}

function Hero({ brief, onCall }: { brief: Brief; onCall: (id: string) => void }) {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const opacity = useTransform(scrollYProgress, [0, 0.95], [1, 0.15]);
  const y = useTransform(scrollYProgress, [0, 1], [0, -48]);
  return (
    <section id="summary" ref={ref} aria-labelledby="summary-title" className="relative scroll-mt-28">
      <motion.div style={reduce ? undefined : { opacity, y }} className="mx-auto max-w-[980px] px-6 pb-4 pt-14 text-center will-change-transform sm:pt-16">
        <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
          <motion.p variants={reveal} className="text-eyebrow">
            <Link to="/" className="hover:underline">
              Companies
            </Link>
            <span className="mx-2 text-hairline">/</span>
            {brief.company.name} ({brief.ticker}){brief.company.sector ? ` · ${brief.company.sector}` : ""}
          </motion.p>
          <motion.div variants={reveal} className="mt-4 flex justify-center">
            <CallPicker brief={brief} onCall={onCall} />
          </motion.div>
          <motion.h1
            variants={reveal}
            id="summary-title"
            className="mx-auto mt-5 max-w-[17ch] text-balance text-[clamp(38px,5.8vw,68px)] font-bold leading-[1.05] tracking-[-0.034em]"
          >
            {headline(brief.summary)}
          </motion.h1>
          <motion.p variants={reveal} className="mx-auto mt-6 max-w-[660px] text-pretty text-[21px] leading-[1.42] text-ink-2">
            {subhead(brief)}
          </motion.p>
          {brief.call.period_label && (
            <motion.p variants={reveal} className="mt-3 text-[14px] text-ink-3">
              Covers {periodLabel(brief.call.period_label)}
              {brief.call.origin === "upload" ? " · uploaded transcript" : ""}
            </motion.p>
          )}
        </motion.div>
        <div className="mt-11">
          <QuestionDots exchanges={brief.exchanges} />
        </div>
      </motion.div>
    </section>
  );
}

function Notices({ brief }: { brief: Brief }) {
  const notes = plainWarnings(brief.warnings);
  if (brief.analyzed && brief.data.voice !== "real")
    notes.push("Voice measures (pace, pauses, pitch, loudness) are sample values until the call recordings are processed. Everything else on this page is real.");
  if (brief.scorer.methods.rules_fallback)
    notes.push(`${plural(brief.scorer.methods.rules_fallback, "question was", "questions were")} judged by simple keyword rules because the AI model wasn't running.`);
  if (!notes.length) return null;
  return (
    <div className="mx-auto mt-8 grid max-w-[860px] gap-2 px-6">
      {notes.map((note) => (
        <motion.p
          key={note}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={gentle}
          className="rounded-2xl border border-partial/30 bg-partial-tint/60 px-5 py-3 text-[15px] text-partial-ink"
        >
          <span className="font-semibold">Heads up: </span>
          {note}
        </motion.p>
      ))}
    </div>
  );
}

function MatterCard({
  label,
  sample,
  figure,
  title,
  detail,
  action,
  onAction,
  tone = "neutral",
}: {
  label: string;
  sample?: boolean;
  figure?: string | null;
  title: string;
  detail: ReactNode;
  action?: string;
  onAction?: () => void;
  tone?: "good" | "bad" | "neutral";
}) {
  const dot = { good: "bg-answered", bad: "bg-deflected", neutral: "bg-gold" }[tone];
  return (
    <motion.article variants={reveal} className="flex flex-col rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-7">
      <p className="flex items-center gap-2 text-[13px] font-semibold text-ink-2">
        <span className={`size-2 rounded-full ${dot}`} aria-hidden />
        {label}
        {sample && <SampleChip />}
      </p>
      {figure && <p className="mt-4 text-[40px] font-semibold leading-none tracking-[-0.04em] tabular-nums text-navy">{figure}</p>}
      <h3 className="mt-3 text-[21px] font-semibold leading-[1.25] tracking-[-0.02em]">{title}</h3>
      <div className="mt-2 text-[15px] leading-[1.5] text-ink-2">{detail}</div>
      {action && onAction && (
        <button onClick={onAction} className="mt-auto self-start pt-4 text-[14px] font-semibold text-gold-dark hover:underline">
          {action} {"›"}
        </button>
      )}
    </motion.article>
  );
}

function WhatMatters({ brief, onJump }: { brief: Brief; onJump: (id: string) => void }) {
  const reduce = useReducedMotion();
  const g = brief.guidance[0];
  const r = rate(brief.summary);
  const usual = usualRate(brief);
  const top = brief.top_changes[0];
  const topNotes = useNotes(brief.ticker, brief.call.call_id, `answer:${top?.exchange_id ?? ""}`, Boolean(top));
  const topNote = top ? topNotes.data?.notes[top.metric] ?? top.note : null;
  const answersTitle =
    r == null
      ? "No questions found"
      : usual == null
        ? `${pct(r)} of questions got a full answer`
        : Math.abs(r - usual) < 0.05
          ? "About as direct as usual"
          : r < usual
            ? "Fewer straight answers than usual"
            : "More straight answers than usual";
  const others = brief.takeaways.filter((t) => t.kind !== "guidance" && t.kind !== "topic_claim" && t.statement);
  return (
    <section aria-labelledby="matters-title" className="mx-auto max-w-[1080px] px-6 pt-16">
      <h2 id="matters-title" className="text-[28px] font-semibold tracking-[-0.025em]">
        What matters on this call
      </h2>
      <motion.div
        variants={stagger(0.07)}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: "-40px" }}
        className="mt-6 grid gap-4 md:grid-cols-3"
      >
        <MatterCard
          label="Guidance"
          sample={brief.data.guidance === "sample"}
          figure={g ? guidanceFigure(g) : null}
          title={g ? guidanceTitle(g) : "No guidance change found"}
          detail={g?.statement ?? "We didn't find an outlook figure we could compare with the previous call."}
          tone={g?.status === "raised" ? "good" : g?.status === "lowered" ? "bad" : "neutral"}
          action={g?.current_quote ? "See the quotes" : undefined}
          onAction={() => scrollToId("guidance-quotes", reduce)}
        />
        <MatterCard
          label="Straight answers"
          sample={brief.data.qa === "sample"}
          figure={r != null ? `${brief.summary.answered} of ${brief.summary.questions}` : null}
          title={answersTitle}
          detail={
            usual != null && r != null
              ? `${pct(r)} got a full answer, vs ${pct(usual)} on ${plural(brief.history.length, "earlier call")}. ${brief.summary.deflected} dodged.`
              : `${brief.summary.deflected} dodged, ${brief.summary.partial} partly answered.`
          }
          tone={usual != null && r != null && r < usual - 0.05 ? "bad" : "neutral"}
          action="Read every question"
          onAction={() => scrollToId("questions", reduce)}
        />
        <MatterCard
          label="Biggest change vs usual"
          sample={top?.source === "sample"}
          figure={top ? top.value_text : null}
          title={top ? topNote ?? top.name : "Nothing stood out"}
          detail={top ? `${top.meaning} ${top.name} on question #${top.order} (${top.speaker}); their usual is ${top.usual_text}.` : "Every answer stayed within the executive's usual range."}
          action={top ? "Open that answer" : undefined}
          onAction={() => top && onJump(top.exchange_id)}
        />
      </motion.div>

      {(g?.current_quote || others.length > 0) && (
        <motion.div
          id="guidance-quotes"
          initial={{ opacity: 0, y: 10 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={gentle}
          className="mt-4 scroll-mt-32 rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-7"
        >
          {g?.current_quote && (
            <div className="grid gap-4 md:grid-cols-2">
              {[
                { label: "Last call", q: g.prior_quote },
                { label: "This call", q: g.current_quote },
              ].map(({ label, q }) =>
                q?.text ? (
                  <figure key={label} className="rounded-2xl bg-gold-tint/60 px-5 py-4">
                    <p className="text-[12px] font-semibold uppercase tracking-[0.04em] text-gold-dark">{label}</p>
                    <blockquote className="mt-2 text-[16px] leading-[1.5]">
                      {"“"}
                      {q.text}
                      {"”"}
                    </blockquote>
                    <figcaption className="mt-1.5 text-[12px] text-ink-2">{q.speaker}, word for word from the transcript</figcaption>
                  </figure>
                ) : null,
              )}
            </div>
          )}
          {others.length > 0 && (
            <ul className={`grid gap-2 ${g?.current_quote ? "mt-5 border-t border-hairline/60 pt-4" : ""}`}>
              {others.map((t) => (
                <li key={t.statement} className="text-[15px] text-ink">
                  <span className="font-semibold">Also flagged: </span>
                  {t.statement}
                </li>
              ))}
            </ul>
          )}
        </motion.div>
      )}

      {brief.open_questions.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={gentle}
          className="mt-4 rounded-[var(--radius-card)] bg-navy p-6 text-white sm:p-8"
        >
          <p className="flex items-center gap-2 text-[13px] font-semibold text-gold">
            What they didn't answer {brief.data.qa === "sample" && <span className="rounded-full border border-dashed border-white/40 px-1.5 text-[10px] uppercase text-white/60">Sample</span>}
          </p>
          <ul className="mt-4 grid gap-3">
            {brief.open_questions.map((q) => (
              <li key={q.question} className="flex items-start gap-3">
                <span className="mt-2 size-1.5 shrink-0 rounded-full bg-deflected" aria-hidden />
                <button onClick={() => onJump(q.exchange_id)} className="text-left text-[17px] leading-[1.4] text-white/90 hover:text-white">
                  {q.question}
                  <span className="ml-2 text-[13px] text-white/50">
                    {q.analyst}
                    {q.firm ? `, ${q.firm}` : ""} {"›"}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </motion.div>
      )}
    </section>
  );
}

/* ---------- 2. Start here ---------- */

function StartCard({ brief, x, rank, onJump }: { brief: Brief; x: BriefExchange; rank: number; onJump: (id: string) => void }) {
  const notes = useNotes(brief.ticker, brief.call.call_id, `answer:${x.exchange_id}`, true);
  const lead =
    x.measures.find((c) => c.group === "voice" && c.z != null && c.headline !== false) ??
    x.measures.find((c) => c.headline !== false) ??
    x.measures[0];
  const note = lead ? notes.data?.notes[lead.metric] ?? lead.note : null;
  return (
    <motion.article variants={reveal} whileHover={{ y: -3 }} transition={snappy} className="flex flex-col rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60">
      <div className="flex items-center justify-between">
        <span className="flex size-9 items-center justify-center rounded-full bg-navy text-[15px] font-semibold text-white">{rank}</span>
        <VerdictChip verdict={x.verdict} />
      </div>
      <p className="mt-4 text-[13px] text-ink-2">
        #{x.order} {"·"} {x.analyst ?? "An analyst"}
        {x.firm ? ` (${x.firm})` : ""} asked {x.speaker}
      </p>
      <p className="mt-1.5 text-[17px] font-medium leading-[1.4] tracking-[-0.015em]">{shorten(x.sub_questions[0]?.question ?? x.question, 150)}</p>
      {lead && (
        <p className="mt-3 rounded-xl bg-canvas px-3 py-2 text-[14px] leading-[1.45] text-ink">
          <span className="font-semibold">{lead.group === "voice" ? "How it sounded: " : "How it read: "}</span>
          {note}
          {lead.source === "sample" && <span className="ml-1.5 align-middle"><SampleChip /></span>}
        </p>
      )}
      {lead && (
        <p className="mt-2 text-[13px] leading-[1.45] text-ink-2">
          <span className="font-semibold text-ink">What it means: </span>
          {lead.meaning}
        </p>
      )}
      <div className="mt-auto flex flex-wrap items-center gap-3 pt-5">
        <button onClick={() => onJump(x.exchange_id)} className="rounded-full bg-navy px-4 py-2 text-[14px] font-semibold text-white hover:bg-navy-2">
          Read the answer
        </button>
        {x.audio_url ? (
          <audio controls preload="none" src={x.audio_url} className="h-9 w-full" aria-label={`Hear the answer to question ${x.order}`} />
        ) : (
          <span className="text-[12px] text-ink-3">Audio plays here once the recording is processed.</span>
        )}
      </div>
    </motion.article>
  );
}

function StartHere({ brief, onJump }: { brief: Brief; onJump: (id: string) => void }) {
  const items = brief.listen_first
    .map((l) => brief.exchanges.find((x) => x.exchange_id === l.exchange_id))
    .filter((x): x is BriefExchange => Boolean(x));
  return (
    <Section
      id="start"
      eyebrow="Start here"
      title="The three answers to check first"
      intro="Ranked by how much of the question was dodged and how far the answer moved from that executive's usual voice. If you only have five minutes, read and listen to these."
      sample={brief.data.qa === "sample"}
    >
      <motion.div variants={stagger(0.08)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-40px" }} className="grid gap-4 md:grid-cols-3">
        {items.map((x, i) => (
          <StartCard key={x.exchange_id} brief={brief} x={x} rank={i + 1} onJump={onJump} />
        ))}
      </motion.div>
    </Section>
  );
}

/* ---------- 3. Q&A ---------- */

const ORDER: Verdict[] = ["deflected", "partial", "answered"];

function Questions({ brief, open, setOpen }: { brief: Brief; open: string | null; setOpen: (id: string | null) => void }) {
  const roles = useMemo(() => Object.fromEntries(brief.executives.map((e) => [e.name, e.role])), [brief]);
  return (
    <Section
      id="questions"
      eyebrow="The Q&A"
      title="Every question, starting with the ones they dodged"
      intro="Each card says what the analyst wanted, what management did, and the exact words that prove it. Below that, every voice and word measure for the answer, ranked by how far it moved from that executive's usual."
      sample={brief.data.qa === "sample"}
    >
      {brief.exchanges.length === 0 && <StateCard title="No questions found">This transcript had no analyst Q&A we could pair.</StateCard>}
      {ORDER.map((verdict) => {
        const items = brief.exchanges.filter((x) => x.verdict === verdict);
        if (!items.length) return null;
        return (
          <div key={verdict} className="mb-16 last:mb-0">
            <div className="mb-6 flex flex-wrap items-center gap-3">
              <VerdictChip verdict={verdict} />
              <h3 className="text-[26px] font-semibold tracking-[-0.025em]">
                {plural(items.length, "question")} {VERDICT_LABEL[verdict].toLowerCase()}
              </h3>
              <p className="w-full text-[16px] text-ink-2">{VERDICT_MEANING[verdict]}</p>
            </div>
            <div className="grid gap-4">
              {items.map((x) => (
                <motion.div key={x.exchange_id} initial={{ opacity: 0, y: 14 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-40px" }} transition={gentle}>
                  <ExchangeCard
                    exchange={x}
                    roles={roles}
                    sample={brief.data.qa === "sample"}
                    expanded={open === x.exchange_id}
                    onToggle={() => setOpen(open === x.exchange_id ? null : x.exchange_id)}
                    extra={
                      <>
                        {x.audio_url && (
                          <div className="mb-4 flex flex-wrap items-center gap-3 rounded-[16px] bg-[#eef3f9] px-4 py-3">
                            <span className="text-[13px] font-semibold text-navy">Hear {x.speaker}'s answer</span>
                            <audio controls preload="none" src={x.audio_url} className="h-9 min-w-[240px] flex-1" aria-label={`Hear the answer to question ${x.order}`} />
                          </div>
                        )}
                        <MeasureList
                          ticker={brief.ticker}
                          callId={brief.call.call_id}
                          scope={`answer:${x.exchange_id}`}
                          measures={x.measures}
                          title={`How this answer compared with ${x.speaker}'s usual`}
                          who={x.speaker}
                        />
                      </>
                    }
                  />
                </motion.div>
              ))}
            </div>
          </div>
        );
      })}
    </Section>
  );
}

/* ---------- 4. People ---------- */

function People({ brief }: { brief: Brief }) {
  const cards = brief.executive_cards;
  return (
    <Section
      id="people"
      eyebrow="The executives"
      title="How each executive answered compared with their usual"
      intro="Their answers on this call against their own earlier calls, every measure ranked by how far it moved. A big change is a reason to listen closely, not proof of anything."
      sample={brief.data.qa === "sample"}
    >
      {cards.length === 0 ? (
        <StateCard title="No executive answers found" />
      ) : (
        <motion.div
          variants={stagger(0.08)}
          initial="hidden"
          whileInView="show"
          viewport={{ once: true, margin: "-60px" }}
          className={`grid items-start gap-5 ${cards.length > 1 ? "lg:grid-cols-2" : "max-w-[760px]"}`}
        >
          {cards.map((card) => {
            const role = roleChangeNote(brief.warnings, card.name);
            return (
              <motion.article key={card.name} variants={reveal} className="rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-7">
                <h3 className="text-[22px] font-semibold tracking-[-0.02em]">{card.name}</h3>
                <p className="text-[14px] text-ink-2">
                  {card.role ?? card.title ?? "Executive"} {"·"} main responder on {plural(card.questions_led, "question")}
                  {card.dodged ? `, dodged ${card.dodged}` : ""}
                </p>
                {role && <p className="mt-3 rounded-xl bg-partial-tint/60 px-3 py-2 text-[13px] text-partial-ink">{role}</p>}
                <div className="mt-5">
                  <MeasureList
                    ticker={brief.ticker}
                    callId={brief.call.call_id}
                    scope={`executive:${card.name}`}
                    measures={card.measures}
                    title="This call vs their earlier calls"
                    subject="This call"
                    who={card.name}
                  />
                </div>
              </motion.article>
            );
          })}
        </motion.div>
      )}
    </Section>
  );
}

/* ---------- 5. Topics ---------- */

function Topics({ brief }: { brief: Brief }) {
  const stats = topicStats(brief.exchanges);
  return (
    <Section id="topics" eyebrow="Topics" title="What analysts asked about" intro={topicSentence(stats)} sample={brief.data.qa === "sample"}>
      {stats.length > 0 && (
        <Card className="p-6 sm:p-8">
          <TopicBars topics={stats} />
          <div className="mt-6 border-t border-hairline/60 pt-4">
            <VerdictLegend note="A question can touch more than one topic." />
          </div>
        </Card>
      )}
    </Section>
  );
}

/* ---------- 6. Numbers ---------- */

function change(row: FinancialRow) {
  if (row.change == null) return <span className="text-ink-3">No earlier period to compare</span>;
  const up = row.change >= 0;
  return (
    <span className={up ? "text-answered" : "text-deflected-ink"}>
      {up ? "▲" : "▼"} {Math.abs(row.change * 100).toFixed(1)}%<span className="text-ink-3"> vs the quarter before</span>
    </span>
  );
}

function signed(x: number | null | undefined) {
  if (x == null) return "–";
  return `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)}%`;
}

function Numbers({ brief }: { brief: Brief }) {
  const [all, setAll] = useState(false);
  const f = brief.financials;
  const m = brief.market;
  const stockSample = brief.data.stock === "sample";
  return (
    <Section id="numbers" eyebrow="The numbers" title="Reported results and how the stock reacted">
      {f.available ? (
        <>
          <p className="mb-4 text-[15px] text-ink-2">
            Latest SEC filing in our snapshot: quarter ended <span className="font-semibold text-ink">{dateLabel(f.latest_period_end)}</span>.
          </p>
          <motion.div variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-40px" }} className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {f.headline.map((row) => (
              <motion.div key={row.metric} variants={reveal} className="rounded-[var(--radius-tile)] bg-surface p-5 ring-1 ring-hairline/60">
                <p className="text-[13px] font-medium text-ink-2">{row.metric.replace(" (loss)", "")}</p>
                <p className="mt-2 text-[34px] font-semibold leading-none tracking-[-0.035em] tabular-nums">{money(row.value, row.unit)}</p>
                <p className="mt-2 text-[13px]">{change(row)}</p>
              </motion.div>
            ))}
          </motion.div>
          <button onClick={() => setAll((v) => !v)} aria-expanded={all} className="mt-4 text-[14px] font-semibold text-gold-dark hover:underline">
            {all ? "Hide the full list" : `See every reported figure (${f.all.length})`}
          </button>
          <AnimatePresence initial={false}>
            {all && (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="mt-3 overflow-x-auto rounded-[var(--radius-tile)] bg-surface ring-1 ring-hairline/60">
                <table className="w-full min-w-[560px] text-left text-[14px]">
                  <thead className="text-[12px] text-ink-3">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Figure</th>
                      <th className="px-4 py-2.5 font-medium">Quarter ended</th>
                      <th className="px-4 py-2.5 font-medium">Reported</th>
                      <th className="px-4 py-2.5 font-medium">Change</th>
                      <th className="px-4 py-2.5 font-medium">Filing</th>
                    </tr>
                  </thead>
                  <tbody>
                    {f.all.map((row) => (
                      <tr key={`${row.metric}-${row.end}`} className="border-t border-hairline/60">
                        <td className="px-4 py-2.5 font-medium">{row.metric.replace(" (loss)", "")}</td>
                        <td className="px-4 py-2.5 text-ink-2">{dateLabel(row.end)}</td>
                        <td className="px-4 py-2.5 tabular-nums">{money(row.value, row.unit)}</td>
                        <td className="px-4 py-2.5">{change(row)}</td>
                        <td className="px-4 py-2.5">
                          {row.filing ? (
                            <a href={row.filing} target="_blank" rel="noopener noreferrer" className="text-gold-dark hover:underline">
                              SEC {"↗"}
                            </a>
                          ) : null}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </motion.div>
            )}
          </AnimatePresence>
          <p className="mt-3 text-[12px] text-ink-3">{f.source}. Snapshot taken {dateLabel(f.snapshot_at)}.</p>
        </>
      ) : (
        <StateCard title="No SEC figures for this company">It isn't in our S&P 500 snapshot.</StateCard>
      )}

      <div className="mt-12">
        <p className="mb-4 flex items-center gap-2 text-[17px] font-semibold tracking-[-0.015em]">
          The stock after the call {stockSample && <SampleChip label="Sample data" />}
        </p>
        {m.available && m.reaction_return != null ? (
          <>
            <motion.div variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true }} className="grid gap-4 sm:grid-cols-3">
              {[
                { label: `${m.ticker ?? brief.ticker}, next close`, value: m.reaction_return },
                { label: `The market (${m.benchmark ?? "SPY"})`, value: m.benchmark_return },
                { label: `${m.ticker ?? brief.ticker} vs the market`, value: m.excess_return },
              ].map((item) => (
                <motion.div key={item.label} variants={reveal} className="rounded-[var(--radius-tile)] bg-surface p-5 ring-1 ring-hairline/60">
                  <p className="text-[13px] font-medium text-ink-2">{item.label}</p>
                  <p className={`mt-2 text-[34px] font-semibold leading-none tracking-[-0.035em] tabular-nums ${(item.value ?? 0) >= 0 ? "text-answered" : "text-deflected-ink"}`}>
                    {signed(item.value)}
                  </p>
                </motion.div>
              ))}
            </motion.div>
            <p className="mt-3 max-w-[760px] text-[12px] leading-relaxed text-ink-3">
              From the last close before the call to the next close. This shows what happened, not a prediction: a few calls from one company are far too
              few to say whether dodging questions moves a stock.{m.source ? ` Source: ${m.source}.` : ""}
            </p>
          </>
        ) : (
          <p className="text-[15px] text-ink-2">No price data for this call on this computer yet.</p>
        )}
      </div>
    </Section>
  );
}

/* ---------- 7. Trust ---------- */

const KIND: Record<DataKind, { label: string; className: string }> = {
  real: { label: "Real", className: "bg-answered-tint text-answered" },
  sample: { label: "Sample", className: "border border-dashed border-ink-3/60 text-ink-3" },
  mixed: { label: "Partly real", className: "bg-partial-tint text-partial-ink" },
  none: { label: "Not available", className: "bg-fill text-ink-3" },
};

function Trust({ brief }: { brief: Brief }) {
  const status = useBriefStatus();
  const ready = Boolean(status.data?.ollama.running && status.data?.ollama.model_available);
  const rows: { label: string; kind: DataKind; note: string }[] = [
    { label: "Questions, verdicts and quotes", kind: brief.data.qa, note: brief.scorer.model ? `Judged by ${modelLabel(brief.scorer.model)}, locally` : "" },
    { label: "Word measures", kind: brief.data.words, note: "Computed from the transcript" },
    { label: "Voice measures", kind: brief.data.voice, note: brief.data.voice === "real" ? "From the call recording" : "Placeholders until the recording is processed" },
    { label: "Guidance", kind: brief.data.guidance, note: brief.data.guidance === "real" ? "Cited from both calls" : "" },
    { label: "Reported results", kind: brief.data.financials, note: "SEC filings" },
    { label: "Stock reaction", kind: brief.data.stock, note: brief.data.stock === "real" ? "WRDS daily prices" : "" },
  ];
  return (
    <Section id="trust" eyebrow="Can you trust it?" title="What's real on this page, and how we check the AI">
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="p-6 sm:p-7">
          <p className="text-[17px] font-semibold tracking-[-0.015em]">Where each part comes from</p>
          <ul className="mt-4 grid gap-3">
            {rows.map((row) => (
              <li key={row.label} className="flex items-center justify-between gap-4 border-t border-hairline/60 pt-3 first:border-t-0 first:pt-0">
                <span>
                  <span className="block text-[15px] font-medium">{row.label}</span>
                  {row.note && <span className="block text-[13px] text-ink-3">{row.note}</span>}
                </span>
                <span className={`shrink-0 rounded-full px-2.5 py-0.5 text-[12px] font-semibold ${KIND[row.kind].className}`}>{KIND[row.kind].label}</span>
              </li>
            ))}
          </ul>
        </Card>
        <Card className="p-6 sm:p-7">
          <p className="text-[17px] font-semibold tracking-[-0.015em]">How the short notes are written</p>
          <p className="mt-3 text-[15px] leading-[1.55] text-ink-2">
            Each note next to a measure is written by <span className="font-semibold text-ink">{status.data?.notes_model ?? "Llama 3.1"}</span>, an open-source
            model running on this computer. Before a note is shown it's checked: 16 words at most, every number must match the data, and no guesses about
            feelings, honesty or the stock. Notes that fail are replaced by a plain template sentence.
          </p>
          <p className={`mt-4 inline-flex items-center gap-2 rounded-full px-3 py-1 text-[13px] font-medium ${ready ? "bg-answered-tint text-answered" : "bg-fill text-ink-2"}`}>
            <span className={`size-1.5 rounded-full ${ready ? "bg-answered" : "bg-partial"}`} />
            {ready ? "Model running: new notes are written live" : "Model off: showing saved or template notes"}
          </p>
        </Card>
      </div>
      <p className="mb-5 mt-12 text-[17px] font-semibold tracking-[-0.015em]">How we tested the Q&A judge</p>
      <TrustGrid />
    </Section>
  );
}

/* ---------- 8. Next ---------- */

function Next({ brief }: { brief: Brief }) {
  return (
    <section className="mx-auto max-w-[1080px] px-6 pt-28">
      <div className="relative rounded-[28px] bg-navy px-6 py-14 text-center text-white sm:px-14">
        <div aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden rounded-[28px]">
          <div className="absolute -right-24 -top-24 size-80 rounded-full bg-gold/20 blur-3xl" />
        </div>
        <h2 className="text-display relative">Look up another company</h2>
        <p className="relative mx-auto mt-3 max-w-[520px] text-[17px] text-white/70">Any S&P 500 name. NVIDIA has live data; the rest show a labeled sample.</p>
        <div className="relative mx-auto mt-8 max-w-[560px]">
          <TickerSearch showSuggestions={false} />
        </div>
        {brief.analyzed && (
          <Link to={`/analyze?ticker=${encodeURIComponent(brief.ticker)}&company=${encodeURIComponent(brief.company.name)}`} className="relative mt-6 inline-block text-[15px] font-semibold text-gold hover:underline">
            Add another {brief.ticker} call {"›"}
          </Link>
        )}
      </div>
    </section>
  );
}

/* ---------- page ---------- */

function BriefSkeleton() {
  return (
    <div className="mx-auto max-w-[980px] px-6 pt-16 text-center" aria-label="Loading">
      <Skeleton className="mx-auto h-4 w-72" />
      <Skeleton className="mx-auto mt-5 h-8 w-56 rounded-full" />
      <Skeleton className="mx-auto mt-6 h-14 w-[80%] rounded-2xl" />
      <Skeleton className="mx-auto mt-3 h-14 w-[55%] rounded-2xl" />
      <Skeleton className="mx-auto mt-7 h-6 w-[60%]" />
      <div className="mt-12 flex justify-center gap-3">
        {Array.from({ length: 8 }, (_, i) => (
          <Skeleton key={i} className="size-11 rounded-full" />
        ))}
      </div>
      <div className="mt-16 grid gap-4 text-left md:grid-cols-3">
        {Array.from({ length: 3 }, (_, i) => (
          <Skeleton key={i} className="h-[220px] rounded-[var(--radius-card)]" />
        ))}
      </div>
    </div>
  );
}

export default function BriefPage() {
  const { ticker = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const callId = params.get("call");
  const symbol = ticker.toUpperCase();
  const reduce = useReducedMotion();
  const { data: brief, error, isPending, isPlaceholderData, refetch } = useBrief(symbol, callId);
  const [open, setOpen] = useState<string | null>(null);
  const callKey = brief?.call.call_id;

  useEffect(() => setOpen(null), [callKey]);

  function jump(id: string) {
    setOpen(id);
    requestAnimationFrame(() => scrollToId(id, reduce));
  }

  if (isPending) return <BriefSkeleton />;
  if (error || !brief) {
    const notFound = error instanceof ApiError && error.status === 404;
    return (
      <div className="px-6 pt-24">
        <StateCard
          tone={notFound ? "neutral" : "error"}
          title={notFound ? "We couldn't find that" : "Couldn't load this company"}
          action={notFound ? <PillLink to="/">Search again</PillLink> : <Button onClick={() => refetch()}>Try again</Button>}
        >
          {notFound ? "Check the ticker, or pick a call from the company page." : error?.message}
        </StateCard>
      </div>
    );
  }
  return (
    <div className={`transition-opacity duration-300 ${isPlaceholderData ? "opacity-60" : ""}`} aria-busy={isPlaceholderData}>
      <LocalNav title={`${brief.company.name} · ${quarterLabel(brief.call.fiscal_quarter)}`} sections={SECTIONS} />
      {!brief.analyzed && <SampleBanner brief={brief} />}
      <Hero brief={brief} onCall={(id) => setParams({ call: id }, { replace: false })} />
      <Notices brief={brief} />
      <WhatMatters brief={brief} onJump={jump} />
      <StartHere brief={brief} onJump={jump} />
      <Questions brief={brief} open={open} setOpen={setOpen} />
      <People brief={brief} />
      <Topics brief={brief} />
      <Numbers brief={brief} />
      <Trust brief={brief} />
      <Next brief={brief} />
    </div>
  );
}
