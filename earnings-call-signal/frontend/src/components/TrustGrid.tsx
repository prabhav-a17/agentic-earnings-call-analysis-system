import { motion } from "motion/react";
import { useEvaluation } from "../api/client";
import { trustFinePrint, trustPoints } from "../insights";
import { reveal, stagger } from "../motion/presets";
import { Skeleton, StateCard } from "./primitives";

/** The automated reliability checks, in plain words (from /api/review/evaluation). */
export default function TrustGrid() {
  const { data: ev, isPending, error } = useEvaluation();
  const points = trustPoints(ev);
  const fine = trustFinePrint(ev);
  if (isPending)
    return (
      <div className="grid gap-4 sm:grid-cols-2" aria-label="Loading the reliability checks">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-[180px] rounded-[var(--radius-card)]" />
        ))}
      </div>
    );
  if (error) return <StateCard tone="error" title="Couldn't load the reliability checks">{error.message}</StateCard>;
  if (!points.length)
    return (
      <StateCard title="The reliability checks haven't been run here yet">
        Run <code className="font-mono text-[13px]">python scripts/run_evaluation.py</code> to test the model on this computer.
      </StateCard>
    );
  return (
    <>
      <motion.div
        variants={stagger(0.07)}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: "-40px" }}
        className="grid gap-4 sm:grid-cols-2"
      >
        {points.map((point) => (
          <motion.article key={point.key} variants={reveal} className="rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-7">
            <p className="text-[44px] font-semibold leading-none tracking-[-0.04em] tabular-nums text-navy">{point.figure}</p>
            <h3 className="mt-3 text-[19px] font-semibold tracking-[-0.02em]">{point.title}</h3>
            <p className="mt-2 text-[15px] leading-[1.5] text-ink-2">{point.detail}</p>
          </motion.article>
        ))}
      </motion.div>
      {fine && <p className="mt-6 max-w-[760px] text-[13px] leading-relaxed text-ink-3">{fine}</p>}
    </>
  );
}
