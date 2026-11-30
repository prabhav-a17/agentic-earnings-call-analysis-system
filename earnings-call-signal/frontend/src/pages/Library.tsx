import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useRef } from "react";
import { Link } from "react-router-dom";
import { useCalls } from "../api/client";
import type { CallIndexEntry } from "../api/types";
import { Button, Code, CountUp, PillAnchor, PillLink, Skeleton, StateCard, VerdictBar } from "../components/primitives";
import { dateLabel, modelLabel, pct, periodLabel, quarterLabel } from "../format";
import { gentle, reveal, snappy, stagger } from "../motion/presets";

function counts(call: CallIndexEntry) {
  return { answered: call.answered ?? 0, partial: call.partial ?? 0, deflected: call.deflected ?? 0 };
}

function Hero({ calls }: { calls?: CallIndexEntry[] }) {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const opacity = useTransform(scrollYProgress, [0, 0.85], [1, 0]);
  const y = useTransform(scrollYProgress, [0, 1], [0, -70]);
  const scale = useTransform(scrollYProgress, [0, 1], [1, 0.96]);
  const latest = calls?.[0];
  const library = calls?.filter((c) => c.origin === "library") ?? [];
  const questions = library.reduce((n, c) => n + c.questions, 0);
  const answered = library.reduce((n, c) => n + (c.answered ?? 0), 0);
  const model = modelLabel(library.find((c) => c.model)?.model) || "a local model";

  return (
    <section ref={ref} className="relative overflow-hidden">
      <motion.div
        style={reduce ? undefined : { opacity, y, scale }}
        className="mx-auto max-w-[980px] px-6 pb-20 pt-24 text-center will-change-transform sm:pt-32"
      >
        <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
          <motion.p variants={reveal} className="text-eyebrow">
            Earnings Call Review Copilot
          </motion.p>
          <motion.h1 variants={reveal} className="text-hero mx-auto mt-3 max-w-[14ch] text-balance">
            Which questions did management actually answer?
          </motion.h1>
          <motion.p variants={reveal} className="mx-auto mt-6 max-w-[640px] text-[21px] leading-[1.38] text-ink-2">
            Every analyst question on NVIDIA's earnings calls, paired with management's answer and judged by an
            open-source model running on this Mac. Each verdict comes with the quote that backs it up.
          </motion.p>
          <motion.div variants={reveal} className="mt-9 flex flex-wrap items-center justify-center gap-3">
            {latest ? <PillLink to={`/calls/${latest.call_id}`}>Open the latest call</PillLink> : null}
            <PillAnchor href="#library">Browse the library</PillAnchor>
          </motion.div>
        </motion.div>

        {library.length > 0 && (
          <motion.dl
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ ...gentle, delay: 0.45 }}
            className="mx-auto mt-16 grid max-w-[720px] grid-cols-3 gap-6 border-t border-hairline/70 pt-8"
          >
            <div>
              <dt className="text-[13px] text-ink-2">Calls in the library</dt>
              <dd className="mt-1 text-[34px] font-semibold tracking-[-0.03em]">
                <CountUp value={library.length} />
              </dd>
            </div>
            <div>
              <dt className="text-[13px] text-ink-2">Analyst questions judged</dt>
              <dd className="mt-1 text-[34px] font-semibold tracking-[-0.03em]">
                <CountUp value={questions} />
              </dd>
            </div>
            <div>
              <dt className="text-[13px] text-ink-2">Fully answered</dt>
              <dd className="mt-1 text-[34px] font-semibold tracking-[-0.03em]">
                <CountUp value={questions ? (answered / questions) * 100 : 0} format={(v) => `${Math.round(v)}%`} />
              </dd>
            </div>
            <p className="col-span-3 text-[12px] text-ink-3">Judged by {model}, running locally. No data leaves the machine.</p>
          </motion.dl>
        )}
      </motion.div>
    </section>
  );
}

function FeaturedCall({ call }: { call: CallIndexEntry }) {
  const c = counts(call);
  const share = call.questions ? c.answered / call.questions : null;
  return (
    <motion.div variants={reveal} className="col-span-full">
      <Link to={`/calls/${call.call_id}`} className="group block">
        <motion.article
          whileHover={{ y: -4 }}
          whileTap={{ scale: 0.995 }}
          transition={snappy}
          className="relative overflow-hidden rounded-[28px] bg-navy p-8 text-white sm:p-12"
        >
          <div aria-hidden className="pointer-events-none absolute -right-24 -top-24 size-80 rounded-full bg-gold/20 blur-3xl" />
          <p className="text-[14px] font-semibold text-gold">Latest call</p>
          <div className="mt-2 flex flex-wrap items-end justify-between gap-8">
            <div>
              <h3 className="text-display">
                {call.company} {quarterLabel(call.fiscal_quarter)}
              </h3>
              <p className="mt-2 text-[17px] text-white/70">
                {periodLabel(call.period_label)}
                {call.period_label ? " · " : ""}call on {dateLabel(call.call_date)}
              </p>
            </div>
            <div className="text-right">
              <p className="text-[56px] font-semibold leading-none tracking-[-0.04em] tabular-nums">{pct(share)}</p>
              <p className="mt-2 text-[15px] text-white/70">of {call.questions} questions fully answered</p>
            </div>
          </div>
          <div className="mt-8">
            <VerdictBar {...c} height={8} delay={0.2} />
            <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-[14px] text-white/75">
              <span>{c.answered} answered</span>
              <span>{c.partial} partial</span>
              <span>{c.deflected} deflected</span>
              <span className="ml-auto font-semibold text-gold transition-transform duration-300 group-hover:translate-x-1">
                Open review {"›"}
              </span>
            </div>
          </div>
        </motion.article>
      </Link>
    </motion.div>
  );
}

function CallTile({ call }: { call: CallIndexEntry }) {
  const c = counts(call);
  const share = call.questions ? c.answered / call.questions : null;
  return (
    <motion.div variants={reveal}>
      <Link to={`/calls/${call.call_id}`} className="group block h-full">
        <motion.article
          whileHover={{ y: -4 }}
          whileTap={{ scale: 0.99 }}
          transition={snappy}
          className="relative flex h-full flex-col rounded-[var(--radius-card)] border border-hairline/60 bg-surface p-6"
        >
          <span
            aria-hidden
            className="pointer-events-none absolute inset-0 rounded-[var(--radius-card)] opacity-0 shadow-[var(--shadow-float)] transition-opacity duration-300 group-hover:opacity-100"
          />
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3 className="text-[24px] font-semibold tracking-[-0.025em]">{quarterLabel(call.fiscal_quarter)}</h3>
              <p className="mt-0.5 text-[14px] text-ink-2">
                {periodLabel(call.period_label) || call.company}
              </p>
            </div>
            {call.origin === "upload" && (
              <span className="rounded-full bg-gold-tint px-2 py-0.5 text-[11px] font-semibold text-gold-dark">Uploaded</span>
            )}
          </div>
          <p className="mt-6 text-[40px] font-semibold leading-none tracking-[-0.04em] tabular-nums">{pct(share)}</p>
          <p className="mt-1.5 text-[13px] text-ink-2">fully answered</p>
          <div className="mt-auto pt-6">
            <VerdictBar {...c} />
            <div className="mt-3 flex items-center justify-between text-[13px] text-ink-2">
              <span>
                {call.questions} questions {"·"} {dateLabel(call.call_date)}
              </span>
              <span className="font-semibold text-gold-dark transition-transform duration-300 group-hover:translate-x-0.5">
                {"›"}
              </span>
            </div>
          </div>
        </motion.article>
      </Link>
    </motion.div>
  );
}

function LibrarySkeleton() {
  return (
    <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3" aria-label="Loading the library">
      <Skeleton className="col-span-full h-[260px] rounded-[28px]" />
      {Array.from({ length: 6 }, (_, i) => (
        <Skeleton key={i} className="h-[236px] rounded-[var(--radius-card)]" />
      ))}
    </div>
  );
}

export default function Library() {
  const { data: calls, error, isPending, refetch } = useCalls();
  const library = calls ?? [];
  const sorted = [...library].sort((a, b) => (a.call_date < b.call_date ? 1 : -1));
  const [latest, ...rest] = sorted;

  return (
    <>
      <Hero calls={sorted} />
      <section id="library" className="mx-auto max-w-[1080px] scroll-mt-20 px-6">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-display">The library</h2>
            <p className="mt-2 text-[17px] text-ink-2">Pick a call to see every question, the verdict, and the proof.</p>
          </div>
        </div>
        {isPending ? (
          <LibrarySkeleton />
        ) : error ? (
          <StateCard tone="error" title="Couldn't load the library" action={<Button onClick={() => refetch()}>Try again</Button>}>
            {error.message}
          </StateCard>
        ) : !latest ? (
          <StateCard title="No reviews yet">
            Build the library first: <Code>python scripts/run_all.py</Code>. Then reload this page.
          </StateCard>
        ) : (
          <motion.div
            variants={stagger(0.07)}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-60px" }}
            className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3"
          >
            <FeaturedCall call={latest} />
            {rest.map((call) => (
              <CallTile key={call.call_id} call={call} />
            ))}
          </motion.div>
        )}
      </section>
    </>
  );
}
