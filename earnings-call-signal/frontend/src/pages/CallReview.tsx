import { AnimatePresence, LayoutGroup, motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ApiError, useReview } from "../api/client";
import type { CallReview as Review, Verdict } from "../api/types";
import ExchangeCard from "../components/ExchangeCard";
import { Button, CountUp, PillLink, SegmentedControl, Skeleton, StateCard, VerdictBar } from "../components/primitives";
import { dateLabel, modelLabel, periodLabel, quarterLabel } from "../format";
import { gentle, reveal, stagger } from "../motion/presets";

type Filter = "all" | Verdict;

function metricText(metric: string, value: number | null): string {
  if (value == null) return "–";
  if (metric === "deflection_rate") return `${Math.round(value * 100)}%`;
  if (metric === "answer_words") return `${Math.round(value)} words`;
  return `${value.toFixed(1)} per 100 words`;
}

function StickyBar({ review }: { review: Review }) {
  const reduce = useReducedMotion();
  const { scrollY } = useScroll();
  const opacity = useTransform(scrollY, [140, 220], [0, 1]);
  const y = useTransform(scrollY, [140, 220], [6, 0]);
  return (
    <div className="frosted sticky top-13 z-30 border-b border-hairline/60">
      <div className="mx-auto flex h-12 max-w-[1080px] items-center justify-between gap-4 px-6">
        <motion.p style={reduce ? undefined : { opacity, y }} className="truncate text-[15px] font-semibold tracking-[-0.02em]">
          {review.company} {quarterLabel(review.fiscal_quarter)}
        </motion.p>
        <div className="flex items-center gap-5 text-[13px]">
          <span className="font-semibold text-ink">Scorecard</span>
          <a href={`/review#${review.call_id}`} className="text-ink-2 hover:text-ink" title="What changed, analyst pressure, market context and method, in the classic view">
            More views {"↗"}
          </a>
        </div>
      </div>
    </div>
  );
}

function Header({ review }: { review: Review }) {
  const methods = review.provenance.scorer_methods;
  const judged = methods.llm
    ? `Judged by ${modelLabel(review.provenance.model)}, locally`
    : "Judged by keyword rules (model offline)";
  return (
    <motion.header variants={stagger(0.07)} initial="hidden" animate="show" className="mx-auto max-w-[1080px] px-6 pb-10 pt-14">
      <motion.p variants={reveal} className="text-eyebrow">
        <Link to="/" className="hover:underline">
          Library
        </Link>
        <span className="mx-2 text-hairline">/</span>
        {review.origin === "upload" ? "Uploaded transcript" : "Library call"} {"·"} {judged}
      </motion.p>
      <motion.h1 variants={reveal} className="text-hero mt-3">
        {review.company} {quarterLabel(review.fiscal_quarter)}
      </motion.h1>
      <motion.p variants={reveal} className="mt-3 text-[21px] text-ink-2">
        {periodLabel(review.period_label)}
        {review.period_label ? " · " : ""}call on {dateLabel(review.call_date)}
      </motion.p>
      <motion.div variants={reveal} className="mt-6 flex flex-wrap gap-2">
        {review.executives.map((e) => (
          <span key={e.name} className="rounded-full border border-hairline/70 bg-surface px-3.5 py-1.5 text-[14px] font-medium">
            {e.name}
            {e.role ? <span className="ml-1.5 font-semibold text-gold-dark">{e.role}</span> : null}
          </span>
        ))}
      </motion.div>
    </motion.header>
  );
}

function Warnings({ warnings }: { warnings: string[] }) {
  if (!warnings.length) return null;
  return (
    <div className="mx-auto mb-8 grid max-w-[1080px] gap-2 px-6">
      {warnings.map((w) => (
        <motion.p
          key={w}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={gentle}
          className="rounded-2xl border border-partial/30 bg-partial-tint/60 px-4 py-3 text-[14px] text-partial-ink"
        >
          {w}
        </motion.p>
      ))}
    </div>
  );
}

function Stat({ label, children, sub }: { label: string; children: React.ReactNode; sub?: string }) {
  return (
    <motion.div variants={reveal} className="rounded-[var(--radius-tile)] bg-surface p-5 ring-1 ring-hairline/60">
      <p className="text-[13px] font-medium text-ink-2">{label}</p>
      <p className="mt-2 text-[40px] font-semibold leading-none tracking-[-0.04em]">{children}</p>
      {sub && <p className="mt-2 text-[13px] text-ink-2">{sub}</p>}
    </motion.div>
  );
}

function SummaryBand({ review }: { review: Review }) {
  const s = review.summary;
  const change = s.largest_change;
  return (
    <section aria-label="Summary" className="mx-auto max-w-[1080px] px-6">
      <motion.div
        variants={stagger(0.06)}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: "-40px" }}
        className="grid grid-cols-2 gap-4 lg:grid-cols-4"
      >
        <Stat label="Questions asked" sub="analyst exchanges in the Q&A">
          <CountUp value={s.questions} />
        </Stat>
        <Stat label="Fully answered" sub={`${s.answered} of ${s.questions}`}>
          <CountUp value={(s.answered_share ?? 0) * 100} format={(v) => `${Math.round(v)}%`} />
        </Stat>
        <Stat label="Partially answered" sub="some parts, or no specifics">
          <CountUp value={s.partial} />
        </Stat>
        <Stat label="Deflected" sub="the question went unanswered">
          <CountUp value={s.deflected} />
        </Stat>
      </motion.div>
      <motion.div
        initial={{ opacity: 0 }}
        whileInView={{ opacity: 1 }}
        viewport={{ once: true }}
        transition={{ duration: 0.4 }}
        className="mt-5 rounded-[var(--radius-tile)] bg-surface p-5 ring-1 ring-hairline/60"
      >
        <VerdictBar answered={s.answered} partial={s.partial} deflected={s.deflected} height={10} delay={0.15} />
        <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-1 text-[13px] text-ink-2">
          <span className="inline-flex items-center gap-2"><span className="size-2 rounded-full bg-answered" />Answered</span>
          <span className="inline-flex items-center gap-2"><span className="size-2 rounded-full bg-partial" />Partial</span>
          <span className="inline-flex items-center gap-2"><span className="size-2 rounded-full bg-deflected" />Deflected</span>
          {change && (
            <span className="ml-auto text-ink">
              <span className="text-ink-2">Biggest change from earlier calls: </span>
              <span className="font-semibold">
                {change.executive}, {change.label.toLowerCase()}
              </span>{" "}
              <span className="text-ink-2">
                ({metricText(change.metric, change.value)} vs {metricText(change.metric, change.baseline_mean)}, z = {change.z > 0 ? "+" : ""}
                {change.z})
              </span>
            </span>
          )}
        </div>
      </motion.div>
    </section>
  );
}

function Scorecard({ review }: { review: Review }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [open, setOpen] = useState<string | null>(null);
  const roles = useMemo(() => Object.fromEntries(review.executives.map((e) => [e.name, e.role])), [review]);
  const counts = useMemo(() => {
    const c = { all: review.exchanges.length, answered: 0, partial: 0, deflected: 0 };
    review.exchanges.forEach((x) => (c[x.verdict] += 1));
    return c;
  }, [review]);
  const shown = review.exchanges.filter((x) => filter === "all" || x.verdict === filter);

  return (
    <section aria-label="Scorecard" className="mx-auto mt-16 max-w-[1080px] px-6">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-display">Scorecard</h2>
          <p className="mt-2 text-[17px] text-ink-2">Every analyst question, the verdict, and the quote behind it.</p>
        </div>
        <SegmentedControl<Filter>
          label="Filter by verdict"
          value={filter}
          onChange={(value) => {
            setFilter(value);
            setOpen(null);
          }}
          options={[
            { value: "all", label: "All", count: counts.all },
            { value: "answered", label: "Answered", count: counts.answered },
            { value: "partial", label: "Partial", count: counts.partial },
            { value: "deflected", label: "Deflected", count: counts.deflected },
          ]}
        />
      </div>
      <LayoutGroup>
        <motion.div layout className="grid gap-4">
          <AnimatePresence mode="popLayout" initial={false}>
            {shown.map((x, i) => (
              <motion.div
                key={x.exchange_id}
                layout
                initial={{ opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0, transition: { ...gentle, delay: Math.min(i, 8) * 0.03 } }}
                exit={{ opacity: 0, scale: 0.98, transition: { duration: 0.18 } }}
              >
                <ExchangeCard
                  exchange={x}
                  roles={roles}
                  expanded={open === x.exchange_id}
                  onToggle={() => setOpen((current) => (current === x.exchange_id ? null : x.exchange_id))}
                />
              </motion.div>
            ))}
          </AnimatePresence>
          {shown.length === 0 && (
            <StateCard title="Nothing here">No exchanges on this call were judged {filter}.</StateCard>
          )}
        </motion.div>
      </LayoutGroup>
    </section>
  );
}

function ReviewSkeleton() {
  return (
    <div className="mx-auto max-w-[1080px] px-6 pt-14" aria-label="Loading the review">
      <Skeleton className="h-4 w-64" />
      <Skeleton className="mt-5 h-16 w-[60%] rounded-2xl" />
      <Skeleton className="mt-4 h-6 w-80" />
      <div className="mt-12 grid grid-cols-2 gap-4 lg:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-[132px] rounded-[var(--radius-tile)]" />
        ))}
      </div>
      <div className="mt-16 grid gap-4">
        {Array.from({ length: 3 }, (_, i) => (
          <Skeleton key={i} className="h-[190px] rounded-[var(--radius-card)]" />
        ))}
      </div>
    </div>
  );
}

export default function CallReview() {
  const { callId } = useParams();
  const { data: review, error, isPending, refetch } = useReview(callId);

  if (isPending) return <ReviewSkeleton />;
  if (error) {
    const notFound = error instanceof ApiError && error.status === 404;
    return (
      <div className="px-6 pt-24">
        <StateCard
          tone={notFound ? "neutral" : "error"}
          title={notFound ? "This call isn't in the library" : "Couldn't load this review"}
          action={notFound ? <PillLink to="/">Back to the library</PillLink> : <Button onClick={() => refetch()}>Try again</Button>}
        >
          {error.message}
        </StateCard>
      </div>
    );
  }
  return (
    <>
      <StickyBar review={review} />
      <Header review={review} />
      <Warnings warnings={review.warnings} />
      <SummaryBand review={review} />
      <Scorecard review={review} />
    </>
  );
}
