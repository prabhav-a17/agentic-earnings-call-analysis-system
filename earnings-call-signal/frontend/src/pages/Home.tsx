import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useRef } from "react";
import type { Verdict } from "../api/types";
import TickerSearch from "../components/TickerSearch";
import { VerdictChip } from "../components/primitives";
import { reveal, stagger } from "../motion/presets";

const STEPS = [
  { title: "Search for a company", body: "Type a ticker like NVDA, or a name like Apple." },
  {
    title: "See which questions got a real answer",
    body: "On every earnings call, analysts ask management questions. We label each answer and show the exact words as proof.",
  },
  {
    title: "Spot anything unusual",
    body: "We compare each answer with how that executive normally talks, like how fast they speak, how often they pause and how specific they are, and point out what changed.",
  },
];

const LABELS: { verdict: Verdict; text: string }[] = [
  { verdict: "answered", text: "They gave what was asked, like a number, a date or a clear reason." },
  { verdict: "partial", text: "They answered some of it, or stayed vague." },
  { verdict: "deflected", text: "They didn't answer: they changed the subject or said they won't share." },
];

export default function Home() {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const opacity = useTransform(scrollYProgress, [0, 0.9], [1, 0]);
  const y = useTransform(scrollYProgress, [0, 1], [0, -60]);
  return (
    <>
      <section ref={ref} className="relative z-10">
        <motion.div style={reduce ? undefined : { opacity, y }} className="mx-auto max-w-[900px] px-6 pb-20 pt-24 text-center will-change-transform sm:pt-32">
          <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
            <motion.h1 variants={reveal} className="text-hero mx-auto max-w-[14ch] text-balance">
              Did management actually answer the question?
            </motion.h1>
            <motion.p variants={reveal} className="mx-auto mt-6 max-w-[560px] text-pretty text-[21px] leading-[1.45] text-ink-2">
              Pick a company. We go through its latest earnings call and tell you, in plain English, which questions the executives really
              answered.
            </motion.p>
            <motion.div variants={reveal} className="relative z-10 mx-auto mt-10 max-w-[600px]">
              <TickerSearch />
            </motion.div>
          </motion.div>
        </motion.div>
      </section>

      <section className="mx-auto max-w-[1080px] px-6 pt-8">
        <motion.h2 initial={{ opacity: 0, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className="text-display text-center">
          How it works
        </motion.h2>
        <motion.ol
          variants={stagger(0.08)}
          initial="hidden"
          whileInView="show"
          viewport={{ once: true, margin: "-60px" }}
          className="mt-10 grid gap-4 md:grid-cols-3"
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
          className="mt-4 grid gap-5 rounded-[var(--radius-card)] bg-surface p-7 ring-1 ring-hairline/60 md:grid-cols-3"
        >
          <motion.p variants={reveal} className="col-span-full text-[17px] font-semibold">
            What the labels mean
          </motion.p>
          {LABELS.map(({ verdict, text }) => (
            <motion.div key={verdict} variants={reveal}>
              <VerdictChip verdict={verdict} />
              <p className="mt-2.5 text-[16px] leading-[1.5] text-ink-2">{text}</p>
            </motion.div>
          ))}
        </motion.div>
      </section>
    </>
  );
}
