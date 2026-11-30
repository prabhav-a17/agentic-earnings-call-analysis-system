import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useRef, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { useCalls } from "../api/client";
import type { Verdict } from "../api/types";
import { MiniTrend, VerdictLegend } from "../components/Charts";
import TickerSearch from "../components/TickerSearch";
import TrustGrid from "../components/TrustGrid";
import { Button, Code, Skeleton, StateCard, VerdictChip } from "../components/primitives";
import { dateLabel, pct, plural, quarterLabel, VERDICT_MEANING } from "../format";
import { answerRate, companies, type Company } from "../insights";
import { reveal, snappy, stagger } from "../motion/presets";

function Hero() {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const opacity = useTransform(scrollYProgress, [0, 0.9], [1, 0]);
  const y = useTransform(scrollYProgress, [0, 1], [0, -60]);
  const scale = useTransform(scrollYProgress, [0, 1], [1, 0.97]);
  return (
    <section ref={ref} className="relative z-10">
      <motion.div style={reduce ? undefined : { opacity, y, scale }} className="mx-auto max-w-[980px] px-6 pb-16 pt-20 text-center will-change-transform sm:pt-28">
        <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
          <motion.p variants={reveal} className="text-eyebrow">
            Earnings Call Review Copilot
          </motion.p>
          <motion.h1 variants={reveal} className="text-hero mx-auto mt-3 max-w-[15ch] text-balance">
            Did management actually answer the question?
          </motion.h1>
          <motion.p variants={reveal} className="mx-auto mt-6 max-w-[640px] text-pretty text-[21px] leading-[1.4] text-ink-2">
            Type a ticker. We line up every analyst question on the earnings call with management's answer, label it{" "}
            <span className="font-semibold text-answered">Answered</span>, <span className="font-semibold text-partial-ink">Partly answered</span> or{" "}
            <span className="font-semibold text-deflected-ink">Dodged</span>, and show the exact quote that proves it.
          </motion.p>
          <motion.div variants={reveal} className="relative z-10 mx-auto mt-10 max-w-[600px]">
            <TickerSearch />
          </motion.div>
        </motion.div>
      </motion.div>
    </section>
  );
}

function Block({ id, eyebrow, title, intro, children }: { id?: string; eyebrow: string; title: string; intro?: string; children: ReactNode }) {
  return (
    <section id={id} className="mx-auto max-w-[1080px] scroll-mt-20 px-6 pt-24">
      <motion.div variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-80px" }}>
        <motion.p variants={reveal} className="text-eyebrow">
          {eyebrow}
        </motion.p>
        <motion.h2 variants={reveal} className="text-display mt-2 max-w-[22ch] text-balance">
          {title}
        </motion.h2>
        {intro && (
          <motion.p variants={reveal} className="mt-4 max-w-[680px] text-[19px] leading-[1.45] text-ink-2">
            {intro}
          </motion.p>
        )}
      </motion.div>
      <div className="mt-10">{children}</div>
    </section>
  );
}

function FeaturedCompany({ company }: { company: Company }) {
  const latest = company.calls[company.calls.length - 1];
  return (
    <motion.div variants={reveal} className="col-span-full">
      <Link to={`/t/${company.ticker}`} className="group block">
        <motion.article
          whileHover={{ y: -4 }}
          whileTap={{ scale: 0.995 }}
          transition={snappy}
          className="relative overflow-hidden rounded-[28px] bg-navy p-8 text-white sm:p-12"
        >
          <div aria-hidden className="pointer-events-none absolute -right-24 -top-24 size-80 rounded-full bg-gold/20 blur-3xl" />
          <p className="relative text-[14px] font-semibold text-gold">Ready-made demo</p>
          <div className="relative mt-2 flex flex-wrap items-end justify-between gap-8">
            <div>
              <h3 className="text-display">
                {company.company} <span className="text-white/50">{company.ticker}</span>
              </h3>
              <p className="mt-2 max-w-[460px] text-[17px] text-white/75">
                {plural(company.calls.length, "earnings call")} and {company.questions} analyst questions, already analyzed. Latest:{" "}
                {quarterLabel(latest.fiscal_quarter)}, {dateLabel(latest.call_date)}.
              </p>
            </div>
            <div className="text-right">
              <p className="text-[56px] font-semibold leading-none tracking-[-0.04em] tabular-nums">{pct(answerRate(company))}</p>
              <p className="mt-2 text-[15px] text-white/70">of questions fully answered</p>
            </div>
          </div>
          <div className="relative mt-10 flex flex-wrap items-end justify-between gap-6">
            <div>
              <MiniTrend calls={company.calls} height={72} dark />
              <p className="mt-2 text-[12px] text-white/55">One bar per call, oldest to newest</p>
            </div>
            <div className="flex flex-col items-end gap-3">
              <VerdictLegend dark />
              <span className="text-[15px] font-semibold text-gold transition-transform duration-300 group-hover:translate-x-1">
                Explore {company.company} {"›"}
              </span>
            </div>
          </div>
        </motion.article>
      </Link>
    </motion.div>
  );
}

function CompanyTile({ company }: { company: Company }) {
  const latest = company.calls[company.calls.length - 1];
  return (
    <motion.div variants={reveal}>
      <Link to={`/t/${company.ticker}`} className="group block h-full">
        <motion.article
          whileHover={{ y: -4 }}
          whileTap={{ scale: 0.99 }}
          transition={snappy}
          className="relative flex h-full flex-col rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60"
        >
          <span
            aria-hidden
            className="pointer-events-none absolute inset-0 rounded-[var(--radius-card)] opacity-0 shadow-[var(--shadow-float)] transition-opacity duration-300 group-hover:opacity-100"
          />
          <h3 className="text-[24px] font-semibold tracking-[-0.025em]">
            {company.ticker} <span className="text-[16px] font-medium text-ink-2">{company.company}</span>
          </h3>
          <p className="mt-1 text-[14px] text-ink-2">
            {plural(company.calls.length, "call")} {"·"} latest {quarterLabel(latest.fiscal_quarter)}
          </p>
          <p className="mt-6 text-[40px] font-semibold leading-none tracking-[-0.04em] tabular-nums">{pct(answerRate(company))}</p>
          <p className="mt-1.5 text-[13px] text-ink-2">of {company.questions} questions fully answered</p>
          <div className="mt-auto flex items-end justify-between pt-6">
            <MiniTrend calls={company.calls} height={40} />
            <span className="text-[14px] font-semibold text-gold-dark transition-transform duration-300 group-hover:translate-x-0.5">Open {"›"}</span>
          </div>
        </motion.article>
      </Link>
    </motion.div>
  );
}

function AddCompanyTile() {
  return (
    <motion.div variants={reveal}>
      <Link to="/analyze" className="group block h-full">
        <motion.article
          whileHover={{ y: -4 }}
          transition={snappy}
          className="flex h-full min-h-[220px] flex-col items-center justify-center rounded-[var(--radius-card)] border-2 border-dashed border-hairline p-6 text-center"
        >
          <span className="flex size-12 items-center justify-center rounded-full bg-fill text-[26px] text-ink-2" aria-hidden>
            +
          </span>
          <h3 className="mt-4 text-[19px] font-semibold tracking-[-0.02em]">Analyze another company</h3>
          <p className="mt-1 max-w-[240px] text-[14px] text-ink-2">Upload any earnings call transcript. It takes a few minutes.</p>
        </motion.article>
      </Link>
    </motion.div>
  );
}

function Companies() {
  const { data: index, error, isPending, refetch } = useCalls();
  const list = companies(index);
  const [featured, ...rest] = list;
  if (isPending)
    return (
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3" aria-label="Loading companies">
        <Skeleton className="col-span-full h-[300px] rounded-[28px]" />
        <Skeleton className="h-[240px] rounded-[var(--radius-card)]" />
        <Skeleton className="h-[240px] rounded-[var(--radius-card)]" />
      </div>
    );
  if (error)
    return (
      <StateCard tone="error" title="Couldn't load the companies" action={<Button onClick={() => refetch()}>Try again</Button>}>
        {error.message}
      </StateCard>
    );
  if (!featured)
    return (
      <StateCard title="Nothing analyzed yet">
        Build the demo library with <Code>python scripts/run_all.py</Code>, or analyze any company by uploading its transcript.
      </StateCard>
    );
  return (
    <motion.div
      variants={stagger(0.07)}
      initial="hidden"
      whileInView="show"
      viewport={{ once: true, margin: "-60px" }}
      className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3"
    >
      <FeaturedCompany company={featured} />
      {rest.map((company) => (
        <CompanyTile key={company.ticker} company={company} />
      ))}
      <AddCompanyTile />
    </motion.div>
  );
}

const STEPS = [
  {
    title: "Pick a company",
    body: "Type its ticker. NVIDIA is ready to go. For any other company, upload the call transcript (PDF or text) or paste it in.",
  },
  {
    title: "We pair questions with answers",
    body: "The app finds every analyst question in the Q&A and the executive answers that follow it.",
  },
  {
    title: "An AI model labels each answer",
    body: "It runs on this computer, so nothing goes to the cloud. Every label comes with the quote that proves it, checked word for word.",
  },
];

const LABELS: Verdict[] = ["answered", "partial", "deflected"];

export default function Home() {
  return (
    <>
      <Hero />

      <Block id="how" eyebrow="How it works" title="Three steps, no jargon">
        <motion.ol
          variants={stagger(0.08)}
          initial="hidden"
          whileInView="show"
          viewport={{ once: true, margin: "-60px" }}
          className="grid gap-4 md:grid-cols-3"
        >
          {STEPS.map((step, i) => (
            <motion.li key={step.title} variants={reveal} className="rounded-[var(--radius-card)] bg-surface p-7 ring-1 ring-hairline/60">
              <span className="flex size-10 items-center justify-center rounded-full bg-navy text-[17px] font-semibold text-white">{i + 1}</span>
              <h3 className="mt-5 text-[21px] font-semibold tracking-[-0.02em]">{step.title}</h3>
              <p className="mt-2 text-[16px] leading-[1.5] text-ink-2">{step.body}</p>
            </motion.li>
          ))}
        </motion.ol>
        <motion.div
          variants={stagger(0.06)}
          initial="hidden"
          whileInView="show"
          viewport={{ once: true, margin: "-60px" }}
          className="mt-4 grid gap-4 rounded-[var(--radius-card)] bg-surface p-7 ring-1 ring-hairline/60 md:grid-cols-3"
        >
          <motion.p variants={reveal} className="col-span-full text-[15px] font-semibold text-ink">
            What the three labels mean
          </motion.p>
          {LABELS.map((verdict) => (
            <motion.div key={verdict} variants={reveal}>
              <VerdictChip verdict={verdict} />
              <p className="mt-2.5 text-[15px] leading-[1.5] text-ink-2">{VERDICT_MEANING[verdict]}</p>
            </motion.div>
          ))}
        </motion.div>
      </Block>

      <Block id="companies" eyebrow="Explore" title="Companies you can open right now" intro="Each one has every analyzed call, how direct management was over time, and the topics they held back on.">
        <Companies />
      </Block>

      <Block id="trust" eyebrow="Can you trust it?" title="We test the AI, so you don't have to take its word" intro="Automated checks run on the NVIDIA library, in plain words.">
        <TrustGrid />
      </Block>
    </>
  );
}
