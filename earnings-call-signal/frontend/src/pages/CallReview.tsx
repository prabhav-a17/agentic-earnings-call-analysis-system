import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useParams } from "react-router-dom";
import { ApiError, useCalls, useEvaluation, useReview } from "../api/client";
import type { CallReview as Review, Verdict } from "../api/types";
import { MetricHistory, QuestionDots, scrollToId, TopicBars } from "../components/Charts";
import ExchangeCard from "../components/ExchangeCard";
import LocalNav from "../components/LocalNav";
import TickerSearch from "../components/TickerSearch";
import TrustGrid from "../components/TrustGrid";
import { Button, PillLink, Skeleton, StateCard, VerdictChip } from "../components/primitives";
import { dateLabel, modelLabel, periodLabel, plural, quarterLabel, VERDICT_LABEL, VERDICT_MEANING } from "../format";
import {
  changePhrase,
  execGroups,
  headline,
  history,
  MEASURE,
  metricValue,
  newTopics,
  plainWarnings,
  roleChangeNote,
  rowLabel,
  signedPct,
  stockSentence,
  subhead,
  takeaways,
  topicSentence,
  topicStats,
  type ExecGroup,
  type History,
  type Takeaway,
} from "../insights";
import { gentle, reveal, stagger } from "../motion/presets";

const SECTIONS = [
  { id: "summary", label: "Summary" },
  { id: "questions", label: "Questions" },
  { id: "changes", label: "Who changed" },
  { id: "topics", label: "Topics" },
  { id: "stock", label: "Stock" },
  { id: "trust", label: "Trust" },
];

/* ---------- Layout helpers ---------- */

function Section({ id, eyebrow, title, intro, children }: { id: string; eyebrow: string; title: string; intro?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="mx-auto max-w-[1080px] scroll-mt-28 px-6 pt-28">
      <motion.div variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-80px" }}>
        <motion.p variants={reveal} className="text-eyebrow">
          {eyebrow}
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

function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-8 ${className}`}>{children}</div>;
}

/* ---------- 1. Summary ---------- */

function Hero({ review, h }: { review: Review; h: History }) {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const opacity = useTransform(scrollYProgress, [0, 0.95], [1, 0.15]);
  const y = useTransform(scrollYProgress, [0, 1], [0, -48]);
  return (
    <section id="summary" ref={ref} aria-labelledby="summary-title" className="scroll-mt-28">
      <motion.div style={reduce ? undefined : { opacity, y }} className="mx-auto max-w-[980px] px-6 pb-6 pt-16 text-center will-change-transform sm:pt-20">
        <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
          <motion.p variants={reveal} className="text-eyebrow">
            <Link to={`/t/${review.ticker}`} className="hover:underline">
              {review.company} ({review.ticker})
            </Link>
            <span className="mx-2 text-hairline">/</span>
            {quarterLabel(review.fiscal_quarter)} earnings call {"·"} {dateLabel(review.call_date)}
          </motion.p>
          <motion.h1
            variants={reveal}
            id="summary-title"
            className="mx-auto mt-4 max-w-[17ch] text-balance text-[clamp(38px,5.8vw,68px)] font-bold leading-[1.05] tracking-[-0.034em]"
          >
            {headline(review)}
          </motion.h1>
          <motion.p variants={reveal} className="mx-auto mt-6 max-w-[660px] text-pretty text-[21px] leading-[1.42] text-ink-2">
            {subhead(review, h)}
          </motion.p>
          {review.period_label && (
            <motion.p variants={reveal} className="mt-3 text-[14px] text-ink-3">
              Covers {periodLabel(review.period_label)}
              {review.origin === "upload" ? " · uploaded transcript" : ""}
            </motion.p>
          )}
        </motion.div>
        <div className="mt-12">
          <QuestionDots exchanges={review.exchanges} />
        </div>
      </motion.div>
    </section>
  );
}

function Warnings({ review }: { review: Review }) {
  const notes = plainWarnings(review);
  if (review.provenance.scorer_methods.rules_fallback)
    notes.unshift(
      `${plural(review.provenance.scorer_methods.rules_fallback, "question was", "questions were")} judged by simple keyword rules because the AI model wasn't running. Treat those labels as rough.`,
    );
  if (!notes.length) return null;
  return (
    <div className="mx-auto mt-10 grid max-w-[860px] gap-2 px-6">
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

const TONE: Record<Takeaway["tone"], string> = { good: "bg-answered", bad: "bg-deflected", neutral: "bg-gold" };
const TARGET: Record<string, string> = { rate: "questions", topic: "topics", change: "changes", stock: "stock", who: "questions" };

function BottomLine({ review, h }: { review: Review; h: History }) {
  const reduce = useReducedMotion();
  const cards = takeaways(review, h);
  return (
    <section aria-labelledby="bottom-line" className="mx-auto max-w-[1080px] px-6 pt-16">
      <h2 id="bottom-line" className="text-[28px] font-semibold tracking-[-0.025em]">
        The bottom line
      </h2>
      <motion.div
        variants={stagger(0.07)}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: "-40px" }}
        className="mt-6 grid gap-4 sm:grid-cols-2"
      >
        {cards.map((card) => (
          <motion.button
            key={card.key}
            variants={reveal}
            whileHover={{ y: -3 }}
            onClick={() => scrollToId(TARGET[card.key], reduce)}
            className="group flex flex-col rounded-[var(--radius-card)] bg-surface p-6 text-left ring-1 ring-hairline/60 sm:p-7"
          >
            <span className="flex items-center gap-2 text-[13px] font-semibold text-ink-2">
              <span className={`size-2 rounded-full ${TONE[card.tone]}`} aria-hidden />
              {card.label}
            </span>
            <span className="mt-3 text-[24px] font-semibold leading-[1.2] tracking-[-0.025em] text-ink">{card.title}</span>
            <span className="mt-2 text-[16px] leading-[1.5] text-ink-2">{card.detail}</span>
            <span className="mt-auto pt-4 text-[14px] font-semibold text-gold-dark transition-transform duration-300 group-hover:translate-x-0.5">
              See the details {"›"}
            </span>
          </motion.button>
        ))}
      </motion.div>
    </section>
  );
}

/* ---------- 2. Questions ---------- */

const ORDER: Verdict[] = ["deflected", "partial", "answered"];

function Questions({ review }: { review: Review }) {
  const [open, setOpen] = useState<string | null>(null);
  const roles = useMemo(() => Object.fromEntries(review.executives.map((e) => [e.name, e.role])), [review]);
  return (
    <Section
      id="questions"
      eyebrow="The questions"
      title="Every question, starting with the ones they dodged"
      intro="Each card says what the analyst wanted, what management did, and the exact words that prove it. Open a card to read the whole exchange."
    >
      {review.exchanges.length === 0 && <StateCard title="No questions found">This transcript had no analyst Q&A we could pair.</StateCard>}
      {ORDER.map((verdict) => {
        const items = review.exchanges.filter((x) => x.verdict === verdict);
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
                <motion.div
                  key={x.exchange_id}
                  initial={{ opacity: 0, y: 14 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, margin: "-40px" }}
                  transition={gentle}
                >
                  <ExchangeCard
                    exchange={x}
                    roles={roles}
                    expanded={open === x.exchange_id}
                    onToggle={() => setOpen((current) => (current === x.exchange_id ? null : x.exchange_id))}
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

/* ---------- 3. Who changed ---------- */

function capitalize(text: string) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function ExecCard({ group, review }: { group: ExecGroup; review: Review }) {
  const [all, setAll] = useState(false);
  const role = roleChangeNote(review, group.executive);
  const insufficient = group.rows.every((row) => row.flag === "insufficient_history");
  return (
    <motion.article variants={reveal} className="rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-7">
      <h3 className="text-[21px] font-semibold tracking-[-0.02em]">{group.executive}</h3>
      {group.role && <p className="text-[14px] text-ink-2">{group.role}</p>}
      {role && <p className="mt-3 rounded-xl bg-partial-tint/60 px-3 py-2 text-[13px] text-partial-ink">{role}</p>}

      {group.answers < 2 ? (
        <p className="mt-4 text-[15px] text-ink-2">Answered only once on this call, which is too little to compare with earlier calls.</p>
      ) : insufficient || !group.comparable ? (
        <p className="mt-4 text-[15px] text-ink-2">
          Not enough earlier calls to compare. We need their answers on at least 3 earlier calls to know what's usual for them.
        </p>
      ) : (
        <>
          {group.changes.length ? (
            <ul className="mt-5 grid gap-6">
              {group.changes.map((row) => (
                <li key={row.metric}>
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <p className="text-[17px] font-semibold leading-[1.3]">{capitalize(changePhrase(row))}</p>
                      <p className="mt-1 text-[14px] text-ink-2">
                        This call: <span className="font-semibold text-ink">{metricValue(row.metric, row.value)}</span> {"·"} Usually:{" "}
                        {metricValue(row.metric, row.baseline_mean)}
                      </p>
                    </div>
                    <span className={`shrink-0 rounded-full px-2.5 py-1 text-[12px] font-semibold ${rowLabel(row).className}`}>{rowLabel(row).label}</span>
                  </div>
                  <div className="mt-3">
                    <MetricHistory row={row} currentQuarter={review.fiscal_quarter} />
                  </div>
                  <p className="mt-2 text-[12px] leading-relaxed text-ink-3">
                    {MEASURE[row.metric]?.help}. Grey bars: earlier calls. Gold: this call. Dashed line: their usual level.
                  </p>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-4 text-[15px] text-ink-2">Answered the way they usually do.</p>
          )}
          {group.normal.length > 0 && (
            <p className="mt-5 text-[14px] text-ink-2">
              <span className="font-semibold text-ink">Normal: </span>
              {group.normal.map((row) => MEASURE[row.metric]?.name.toLowerCase() ?? row.label).join(", ")}.
            </p>
          )}
        </>
      )}

      <button onClick={() => setAll((v) => !v)} aria-expanded={all} className="mt-5 text-[14px] font-semibold text-gold-dark hover:underline">
        {all ? "Hide the numbers" : "See all 5 measures"}
      </button>
      {all && (
        <motion.table initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-3 w-full text-left text-[14px]">
          <thead>
            <tr className="text-[12px] text-ink-3">
              <th className="py-1.5 font-medium">Measure</th>
              <th className="py-1.5 font-medium">This call</th>
              <th className="py-1.5 font-medium">Usually</th>
              <th className="py-1.5 font-medium">
                <span className="sr-only">Label</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {group.rows.map((row) => (
              <tr key={row.metric} className="border-t border-hairline/60">
                <td className="py-2 pr-2" title={MEASURE[row.metric]?.help}>
                  {MEASURE[row.metric]?.name ?? row.label}
                </td>
                <td className="py-2 pr-2 tabular-nums">{metricValue(row.metric, row.value)}</td>
                <td className="py-2 pr-2 tabular-nums text-ink-2">{metricValue(row.metric, row.baseline_mean)}</td>
                <td className="py-2 text-right">
                  <span className={`whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-semibold ${rowLabel(row).className}`}>{rowLabel(row).label}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </motion.table>
      )}
    </motion.article>
  );
}

function Changes({ review }: { review: Review }) {
  const groups = execGroups(review);
  const changes = groups.flatMap((g) => g.changes);
  const comparable = groups.some((g) => g.comparable);
  const intro = !comparable
    ? `We compare each executive with their own earlier calls, but ${review.company} doesn't have enough earlier calls here yet. Add more calls to see this.`
    : changes.length
      ? `We compare each executive with their own earlier calls: how long they talk, how much they hedge, how many numbers they give, how often they dodge, and how much they talk about the future. ${changes.length === 1 ? "One thing stood out." : `${changes.length} things stood out.`}`
      : "We compare each executive with their own earlier calls. Nothing stood out: everyone answered about the way they usually do.";
  return (
    <Section id="changes" eyebrow="Who sounded different" title="Did anyone answer differently from usual?" intro={intro}>
      {groups.length === 0 ? (
        <StateCard title="No executive answers found" />
      ) : (
        <motion.div
          variants={stagger(0.08)}
          initial="hidden"
          whileInView="show"
          viewport={{ once: true, margin: "-60px" }}
          className="grid items-start gap-5 lg:grid-cols-2"
        >
          {groups.map((group) => (
            <ExecCard key={group.executive} group={group} review={review} />
          ))}
        </motion.div>
      )}
      <p className="mt-6 max-w-[760px] text-[13px] leading-relaxed text-ink-3">
        {"“"}Very different{"”"} means far outside their usual range on earlier calls (2 or more standard deviations); {"“"}a bit
        different{"”"} means noticeably outside it (1.5 or more). Only calls before this one count, so nothing from the future leaks in. A change
        is a reason to read closely, not proof of anything.
      </p>
    </Section>
  );
}

/* ---------- 4. Topics ---------- */

function Topics({ review }: { review: Review }) {
  const stats = topicStats(review).filter((t) => t.topic !== "other");
  const fresh = newTopics(review);
  return (
    <Section id="topics" eyebrow="Topics" title="What analysts asked about" intro={topicSentence(review)}>
      {stats.length === 0 ? (
        <StateCard title="No topics matched">These questions didn't match any topic on our list.</StateCard>
      ) : (
        <Panel>
          <TopicBars topics={stats} />
          <div className="mt-6 flex flex-wrap gap-x-6 gap-y-1 border-t border-hairline/60 pt-4 text-[13px] text-ink-2">
            <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-answered" />Answered</span>
            <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-partial" />Partly answered</span>
            <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full bg-deflected" />Dodged</span>
            <span className="text-ink-3">A question can touch more than one topic.</span>
          </div>
        </Panel>
      )}
      {fresh.length > 0 && (
        <p className="mt-5 text-[16px] text-ink-2">
          <span className="font-semibold text-ink">New this call: </span>
          {fresh.join(", ")}. Analysts hadn't asked about {fresh.length === 1 ? "this" : "these"} on the earlier calls here.
        </p>
      )}
    </Section>
  );
}

/* ---------- 5. Stock ---------- */

function Figure({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: "up" | "down" }) {
  return (
    <motion.div variants={reveal} className="rounded-[var(--radius-tile)] bg-surface p-6 ring-1 ring-hairline/60">
      <p className="text-[14px] font-medium text-ink-2">{label}</p>
      <p
        className={`mt-2 text-[44px] font-semibold leading-none tracking-[-0.04em] tabular-nums ${
          tone === "up" ? "text-answered" : tone === "down" ? "text-deflected-ink" : "text-ink"
        }`}
      >
        {value}
      </p>
      {sub && <p className="mt-2 text-[13px] text-ink-2">{sub}</p>}
    </motion.div>
  );
}

function Stock({ review }: { review: Review }) {
  const m = review.market;
  const sentence = stockSentence(review);
  const tone = (x: number | null) => (x == null ? undefined : x >= 0 ? "up" : "down");
  return (
    <Section id="stock" eyebrow="The stock" title="How the stock moved after the call" intro={sentence ?? undefined}>
      {sentence ? (
        <>
          <motion.div
            variants={stagger(0.07)}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-40px" }}
            className="grid gap-4 sm:grid-cols-3"
          >
            <Figure label={`${m.ticker ?? review.ticker} after the call`} value={signedPct(m.reaction_return)} tone={tone(m.reaction_return)} />
            <Figure label={`The market (${m.benchmark ?? "SPY"}), same day`} value={signedPct(m.benchmark_return)} tone={tone(m.benchmark_return)} />
            <Figure label={`${m.ticker ?? review.ticker} vs the market`} value={signedPct(m.excess_return)} sub="The stock's move minus the market's" tone={tone(m.excess_return)} />
          </motion.div>
          <p className="mt-6 max-w-[760px] text-[13px] leading-relaxed text-ink-3">
            This shows what happened, not a prediction. A handful of calls from one company is far too few to say whether dodging questions moves a
            stock. {m.source ? `Source: ${m.source}.` : ""}
          </p>
        </>
      ) : (
        <StateCard title="No stock data for this call">
          {review.origin === "upload"
            ? "Stock moves are only loaded for the calls in the library."
            : "Price data for this date isn't on this computer yet."}
        </StateCard>
      )}
    </Section>
  );
}

/* ---------- 6. Trust ---------- */

function Trust({ review }: { review: Review }) {
  const { data: ev } = useEvaluation();
  const llm = review.provenance.scorer_methods.llm ?? 0;
  const intro = llm
    ? `This call was judged by ${modelLabel(review.provenance.model)}, an open-source AI model running on this computer. Nothing was sent to the cloud. Here's how we tested it${
        ev?.exchanges ? ` on the ${ev.exchanges} questions in the library` : ""
      }.`
    : "This call was judged by simple keyword rules because the AI model wasn't running, so its labels are rough. Here's how the AI model itself was tested.";
  return (
    <Section id="trust" eyebrow="Can you trust it?" title="How we check the AI" intro={intro}>
      <TrustGrid />
    </Section>
  );
}

/* ---------- 7. Next ---------- */

function Next({ review }: { review: Review }) {
  return (
    <section className="mx-auto max-w-[1080px] px-6 pt-28">
      <div className="relative rounded-[28px] bg-navy px-6 py-14 text-center text-white sm:px-14">
        <div aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden rounded-[28px]">
          <div className="absolute -right-24 -top-24 size-80 rounded-full bg-gold/20 blur-3xl" />
        </div>
        <h2 className="text-display relative">Look at another company</h2>
        <p className="relative mx-auto mt-3 max-w-[520px] text-[17px] text-white/70">
          Type any ticker. If we haven't analyzed it yet, you can upload its call transcript.
        </p>
        <div className="relative mx-auto mt-8 max-w-[560px]">
          <TickerSearch showSuggestions={false} />
        </div>
        <Link to={`/t/${review.ticker}`} className="relative mt-6 inline-block text-[15px] font-semibold text-gold hover:underline">
          See every {review.company} call {"›"}
        </Link>
      </div>
    </section>
  );
}

/* ---------- Page ---------- */

function ReviewSkeleton() {
  return (
    <div className="mx-auto max-w-[980px] px-6 pt-20 text-center" aria-label="Loading the review">
      <Skeleton className="mx-auto h-4 w-72" />
      <Skeleton className="mx-auto mt-6 h-14 w-[80%] rounded-2xl" />
      <Skeleton className="mx-auto mt-3 h-14 w-[55%] rounded-2xl" />
      <Skeleton className="mx-auto mt-7 h-6 w-[60%]" />
      <div className="mt-12 flex justify-center gap-3">
        {Array.from({ length: 8 }, (_, i) => (
          <Skeleton key={i} className="size-11 rounded-full" />
        ))}
      </div>
      <div className="mt-16 grid gap-4 text-left sm:grid-cols-2">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-[170px] rounded-[var(--radius-card)]" />
        ))}
      </div>
    </div>
  );
}

export default function CallReview() {
  const { callId } = useParams();
  const { data: review, error, isPending, refetch } = useReview(callId);
  const { data: index } = useCalls();
  const h = useMemo(() => (review ? history(review, index) : { earlier: [], avgRate: null }), [review, index]);

  if (isPending) return <ReviewSkeleton />;
  if (error) {
    const notFound = error instanceof ApiError && error.status === 404;
    return (
      <div className="px-6 pt-24">
        <StateCard
          tone={notFound ? "neutral" : "error"}
          title={notFound ? "We don't have this call" : "Couldn't load this review"}
          action={notFound ? <PillLink to="/">Find a company</PillLink> : <Button onClick={() => refetch()}>Try again</Button>}
        >
          {notFound ? "It may have been removed, or the link is wrong." : error.message}
        </StateCard>
      </div>
    );
  }
  return (
    <>
      <LocalNav title={`${review.company} ${quarterLabel(review.fiscal_quarter)}`} sections={SECTIONS} />
      <Hero review={review} h={h} />
      <Warnings review={review} />
      <BottomLine review={review} h={h} />
      <Questions review={review} />
      <Changes review={review} />
      <Topics review={review} />
      <Stock review={review} />
      <Trust review={review} />
      <Next review={review} />
    </>
  );
}
