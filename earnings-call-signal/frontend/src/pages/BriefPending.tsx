import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useAnalysis, useStartAnalysis } from "../api/client";
import type { AnalysisJob, PendingBrief, StepState } from "../api/types";
import Financials from "../components/Financials";
import { Code } from "../components/primitives";
import { gentle, reveal, stagger } from "../motion/presets";

const HOW = [
  { title: "Find the calls", body: "Our sourcing agent searches public podcast feeds for the company's recent earnings-call replays and downloads them." },
  { title: "Transcribe and label", body: "Whisper turns the audio into text on this computer. The labeling agent finds the Q&A and who is talking." },
  { title: "Judge every answer", body: "Qwen, running locally, decides whether each question was answered, and every quote is checked against the transcript." },
  { title: "Compare", body: "Each answer's voice and wording is compared with the same executive on the company's earlier calls." },
];

function elapsed(from?: string, to?: string | null) {
  if (!from) return "";
  const seconds = Math.max(0, ((to ? Date.parse(to) : Date.now()) - Date.parse(from)) / 1000);
  const m = Math.floor(seconds / 60);
  return m >= 1 ? `${m} min ${Math.round(seconds % 60)} s` : `${Math.round(seconds)} s`;
}

function StepIcon({ state }: { state: StepState }) {
  if (state === "done")
    return (
      <span className="grid size-7 place-items-center rounded-full bg-answered text-white" aria-label="done">
        <svg viewBox="0 0 12 12" className="size-3.5">
          <path d="M2.5 6.2l2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </span>
    );
  if (state === "failed")
    return (
      <span className="grid size-7 place-items-center rounded-full bg-deflected text-white" aria-label="failed">
        <svg viewBox="0 0 12 12" className="size-3">
          <path d="M3 3l6 6M9 3l-6 6" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
        </svg>
      </span>
    );
  if (state === "running")
    return (
      <span className="relative grid size-7 place-items-center" aria-label="running">
        <span className="absolute inset-0 animate-spin rounded-full border-2 border-gold/25 border-t-gold" />
        <span className="size-2 rounded-full bg-gold" />
      </span>
    );
  return <span className="grid size-7 place-items-center rounded-full ring-1 ring-hairline" aria-label="waiting" />;
}

function Progress({ job }: { job: AnalysisJob }) {
  const [, tick] = useState(0);
  const [log, setLog] = useState(false);
  useEffect(() => {
    if (job.state !== "running") return;
    const id = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [job.state]);
  return (
    <div className="rounded-[var(--radius-card)] bg-surface p-6 text-left ring-1 ring-hairline/60 sm:p-8">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-[17px] font-semibold tracking-[-0.015em]">
          {job.state === "running" ? "Analyzing…" : job.state === "done" ? "Done" : "The analysis stopped"}
        </p>
        <p className="text-[13px] tabular-nums text-ink-3">{elapsed(job.started_at, job.finished_at)}</p>
      </div>
      <ol className="mt-5 grid gap-4">
        {(job.steps ?? []).map((step) => (
          <li key={step.id} className="flex items-start gap-3">
            <StepIcon state={step.state} />
            <div className="min-w-0 pt-0.5">
              <p className={`text-[15px] font-medium ${step.state === "waiting" ? "text-ink-3" : "text-ink"}`}>{step.label}</p>
              <AnimatePresence mode="wait" initial={false}>
                {step.detail && step.state !== "waiting" && (
                  <motion.p
                    key={step.detail}
                    initial={{ opacity: 0, y: 3 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={gentle}
                    className="text-[13px] text-ink-2"
                  >
                    {step.detail}
                  </motion.p>
                )}
              </AnimatePresence>
            </div>
          </li>
        ))}
      </ol>
      {job.error && <p className="mt-5 rounded-xl bg-deflected-tint/60 px-4 py-3 text-[14px] text-deflected-ink">{job.error}</p>}
      {Boolean(job.log?.length) && (
        <div className="mt-5">
          <button onClick={() => setLog((v) => !v)} aria-expanded={log} className="text-[13px] font-semibold text-gold-dark hover:underline">
            {log ? "Hide the details" : "Show what the agents are doing"}
          </button>
          {log && (
            <pre className="mt-2 max-h-56 overflow-auto rounded-xl bg-canvas p-3 text-[11px] leading-relaxed text-ink-2">{job.log?.join("\n")}</pre>
          )}
        </div>
      )}
    </div>
  );
}

/** A company we haven't analyzed yet: its SEC figures and one button that runs the agents. */
export default function BriefPending({ brief, onReady }: { brief: PendingBrief; onReady: () => void }) {
  const reduce = useReducedMotion();
  const start = useStartAnalysis(brief.ticker);
  const [calls, setCalls] = useState(4);
  const analysis = useAnalysis(brief.ticker, true);
  const job = analysis.data ?? brief.analysis;
  const blocked = start.data?.state === "blocked" || start.data?.state === "busy" ? start.data : null;
  const showProgress = Boolean(job && job.state !== "none");
  const missing = brief.requirements.missing;

  useEffect(() => {
    if (job?.state === "done") onReady();
  }, [job?.state, onReady]);

  async function begin() {
    const result = await start.mutateAsync(calls);
    if (result.state === "running") analysis.refetch();
  }

  return (
    <div>
      <section className="mx-auto max-w-[900px] px-6 pb-6 pt-14 text-center sm:pt-16">
        <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
          <motion.p variants={reveal} className="text-eyebrow">
            <Link to="/" className="hover:underline">
              Companies
            </Link>
            <span className="mx-2 text-hairline">/</span>
            {brief.company.name} ({brief.ticker}){brief.company.sector ? ` · ${brief.company.sector}` : ""}
          </motion.p>
          <motion.h1 variants={reveal} className="mx-auto mt-5 max-w-[18ch] text-balance text-[clamp(36px,5.4vw,62px)] font-bold leading-[1.06] tracking-[-0.034em]">
            {job?.state === "running" ? `Analyzing ${brief.company.name}` : `We haven't listened to ${brief.company.name}'s calls yet`}
          </motion.h1>
          <motion.p variants={reveal} className="mx-auto mt-5 max-w-[620px] text-pretty text-[19px] leading-[1.45] text-ink-2">
            {job?.state === "running"
              ? "You can leave this page open. The first time takes a while because each call is downloaded and transcribed on this computer."
              : "One click finds the company's recent earnings calls, transcribes them on this computer and judges every answer. The first time takes about half an hour."}
          </motion.p>
        </motion.div>
      </section>

      <section className="mx-auto max-w-[760px] px-6">
        <AnimatePresence mode="wait" initial={false}>
          {showProgress && job && job.state !== "done" ? (
            <motion.div key="progress" initial={{ opacity: 0, y: reduce ? 0 : 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={gentle}>
              <Progress job={job} />
              {job.state === "failed" && (
                <div className="mt-4 text-center">
                  <button onClick={begin} className="rounded-full bg-gold px-5 py-2.5 text-[15px] font-semibold text-navy hover:bg-[#a5843f]">
                    Try again
                  </button>
                </div>
              )}
            </motion.div>
          ) : (
            <motion.div key="start" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="text-center">
              {missing.length ? (
                <div className="rounded-[var(--radius-card)] bg-surface p-6 text-left ring-1 ring-hairline/60">
                  <p className="text-[17px] font-semibold">This computer needs {missing.length === 1 ? "one thing" : "a few things"} first</p>
                  <ul className="mt-3 grid gap-2 text-[14px] text-ink-2">
                    {missing.map((m) => {
                      const [text, cmd] = m.split(": ");
                      return (
                        <li key={m}>
                          {text}: <Code>{cmd}</Code>
                        </li>
                      );
                    })}
                  </ul>
                  <p className="mt-3 text-[13px] text-ink-3">Then restart the app and come back to this page.</p>
                </div>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-center gap-3">
                    <motion.button
                      whileTap={{ scale: 0.97 }}
                      onClick={begin}
                      disabled={start.isPending}
                      className="rounded-full bg-gold px-6 py-3 text-[16px] font-semibold text-navy shadow-sm hover:bg-[#a5843f] disabled:opacity-60"
                    >
                      {start.isPending ? "Starting…" : `Analyze ${brief.company.name}`}
                    </motion.button>
                    <label className="flex items-center gap-2 text-[14px] text-ink-2">
                      Calls
                      <select
                        value={calls}
                        onChange={(e) => setCalls(Number(e.target.value))}
                        className="rounded-full bg-surface px-3 py-1.5 text-[14px] font-semibold ring-1 ring-hairline/70"
                      >
                        {[3, 4, 5, 6].map((n) => (
                          <option key={n} value={n}>
                            {n}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                  {!brief.requirements.ollama.model_available && (
                    <p className="mt-3 text-[13px] text-ink-3">Qwen isn't running, so answers would be judged by simple keyword rules. Start Ollama for the full judge.</p>
                  )}
                  {(blocked || start.error) && (
                    <p className="mt-3 text-[14px] text-deflected-ink">{blocked?.error ?? (start.error as Error).message}</p>
                  )}
                  <p className="mt-4 text-[13px] text-ink-3">
                    Have a transcript instead?{" "}
                    <Link
                      to={`/analyze?ticker=${encodeURIComponent(brief.ticker)}&company=${encodeURIComponent(brief.company.name)}`}
                      className="font-semibold text-gold-dark hover:underline"
                    >
                      Upload it
                    </Link>
                  </p>
                </>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </section>

      <section className="mx-auto max-w-[1080px] px-6 pt-20">
        <p className="text-eyebrow">How it works</p>
        <motion.ol variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true }} className="mt-4 grid gap-4 md:grid-cols-4">
          {HOW.map((step, i) => (
            <motion.li key={step.title} variants={reveal} className="rounded-[var(--radius-tile)] bg-surface p-5 ring-1 ring-hairline/60">
              <p className="text-[13px] font-semibold tabular-nums text-gold-dark">{i + 1}</p>
              <p className="mt-1 text-[16px] font-semibold tracking-[-0.015em]">{step.title}</p>
              <p className="mt-1.5 text-[14px] leading-[1.5] text-ink-2">{step.body}</p>
            </motion.li>
          ))}
        </motion.ol>
      </section>

      <section className="mx-auto max-w-[1080px] px-6 pb-10 pt-20">
        <p className="text-eyebrow">The numbers</p>
        <h2 className="text-display mt-2">Reported results</h2>
        <div className="mt-8">
          <Financials f={brief.financials} />
        </div>
      </section>
    </div>
  );
}
