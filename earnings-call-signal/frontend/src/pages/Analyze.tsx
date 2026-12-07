import { useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { useAnalyze, useJob, useStatus } from "../api/client";
import type { Job } from "../api/types";
import { Button, SegmentedControl, StateCard } from "../components/primitives";
import { modelLabel } from "../format";
import { easeOut, gentle, reveal, snappy, stagger } from "../motion/presets";

const STEPS: { key: Job["step"]; label: string }[] = [
  { key: "parsing", label: "Reading the transcript" },
  { key: "pairing", label: "Finding each analyst question and its answer" },
  { key: "scoring", label: "Judging each answer" },
  { key: "comparing", label: "Comparing with earlier calls" },
  { key: "building", label: "Building the page" },
];
const STEP_INDEX: Record<Job["step"], number> = { queued: -1, parsing: 0, pairing: 1, scoring: 2, comparing: 3, building: 4, done: 5 };

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="block">
      <span className="text-[14px] font-semibold text-ink">{label}</span>
      {hint && <span className="ml-2 text-[13px] text-ink-3">{hint}</span>}
      <div className="mt-1.5">{children}</div>
    </label>
  );
}

const INPUT =
  "h-12 w-full rounded-[14px] bg-surface px-4 text-[17px] text-ink ring-1 ring-hairline outline-none transition-shadow placeholder:text-ink-3 focus:ring-2 focus:ring-gold/60";

function Check({ state }: { state: "done" | "active" | "todo" }) {
  if (state === "done")
    return (
      <motion.span initial={{ scale: 0.4 }} animate={{ scale: 1 }} transition={snappy} className="flex size-7 items-center justify-center rounded-full bg-answered text-white">
        <svg viewBox="0 0 12 12" className="size-3.5" aria-hidden>
          <path d="M2.5 6.2l2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </motion.span>
    );
  if (state === "active")
    return (
      <span className="relative flex size-7 items-center justify-center">
        <motion.span
          className="absolute inset-0 rounded-full border-2 border-gold border-t-transparent"
          animate={{ rotate: 360 }}
          transition={{ repeat: Infinity, duration: 0.9, ease: "linear" }}
        />
      </span>
    );
  return <span className="size-7 rounded-full border-2 border-hairline" />;
}

function Progress({ job, startedAt, onRetry }: { job: Job | undefined; startedAt: number; onRetry: () => void }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const seconds = Math.round((now - startedAt) / 1000);
  const current = job ? STEP_INDEX[job.step] : -1;
  if (job?.status === "error")
    return (
      <StateCard tone="error" title="We couldn't analyze this transcript" action={<Button onClick={onRetry}>Try again</Button>}>
        {job.error}
        <span className="mt-2 block text-[13px]">
          It works best with FactSet or Bloomberg call transcripts that include the question-and-answer section.
        </span>
      </StateCard>
    );
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={gentle}
      role="status"
      aria-live="polite"
      className="rounded-[var(--radius-card)] bg-surface p-7 ring-1 ring-hairline/60 sm:p-9"
    >
      <p className="text-[21px] font-semibold tracking-[-0.02em]">Analyzing the call{"…"}</p>
      <p className="mt-1 text-[15px] text-ink-2">
        {seconds}s so far. With the AI model this takes about 20 seconds per question. You can leave this page open.
      </p>
      <ol className="mt-7 grid gap-4">
        {STEPS.map((step, i) => {
          const state = i < current ? "done" : i === current ? "active" : "todo";
          const scoring = step.key === "scoring" && job && job.total > 0;
          return (
            <li key={step.key} className="flex items-start gap-4">
              <Check state={state} />
              <div className="flex-1 pt-0.5">
                <p className={`text-[17px] ${state === "todo" ? "text-ink-3" : "font-medium text-ink"}`}>
                  {step.label}
                  {scoring && (
                    <span className="ml-2 tabular-nums text-ink-2">
                      {job.done} of {job.total}
                    </span>
                  )}
                </p>
                {scoring && state === "active" && (
                  <div className="mt-2 h-2 overflow-hidden rounded-full bg-fill">
                    <motion.div
                      className="h-full origin-left rounded-full bg-gold"
                      animate={{ scaleX: job.total ? job.done / job.total : 0 }}
                      transition={{ duration: 0.5, ease: easeOut }}
                    />
                  </div>
                )}
              </div>
            </li>
          );
        })}
      </ol>
      {job?.note && <p className="mt-6 rounded-2xl bg-partial-tint/60 px-4 py-3 text-[14px] text-partial-ink">{job.note}</p>}
    </motion.div>
  );
}

export default function Analyze() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const status = useStatus();
  const analyze = useAnalyze();

  const [ticker, setTicker] = useState((params.get("ticker") ?? "").toUpperCase());
  const [company, setCompany] = useState(params.get("company") ?? "");
  const [year, setYear] = useState(String(new Date().getFullYear()));
  const [quarter, setQuarter] = useState("Q3");
  const [callDate, setCallDate] = useState("");
  const [mode, setMode] = useState<"file" | "paste">("file");
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [useModel, setUseModel] = useState(true);
  const [dragging, setDragging] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [job, setJob] = useState<{ jobId: string; startedAt: number } | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const jobQuery = useJob(job?.jobId ?? null);

  const modelReady = Boolean(status.data?.ollama.running && status.data?.ollama.model_available);
  const modelName = modelLabel(status.data?.model) || "the AI model";

  useEffect(() => {
    const data = jobQuery.data;
    if (data?.status === "done" && data.call_id) {
      queryClient.invalidateQueries({ queryKey: ["calls"] });
      queryClient.invalidateQueries({ queryKey: ["brief"] });
      queryClient.invalidateQueries({ queryKey: ["companies"] });
      navigate(`/t/${encodeURIComponent(ticker.trim().toUpperCase())}?call=${encodeURIComponent(data.call_id)}`);
    }
  }, [jobQuery.data, navigate, queryClient, ticker]);

  function submit(event: React.FormEvent) {
    event.preventDefault();
    setProblem(null);
    const symbol = ticker.trim().toUpperCase();
    if (!/^[A-Z.]{1,10}$/.test(symbol)) return setProblem("Enter the ticker using letters only, like AAPL.");
    if (!/^\d{4}$/.test(year)) return setProblem("Enter the fiscal year as four digits, like 2026.");
    if (!callDate) return setProblem("Pick the date of the call.");
    let upload = file;
    if (mode === "paste") {
      if (text.trim().length < 200) return setProblem("Paste the whole transcript, including the question-and-answer section.");
      upload = new File([text], "transcript.txt", { type: "text/plain" });
    }
    if (!upload) return setProblem("Choose the transcript file (PDF or TXT).");
    if (upload.size > 25 * 1024 * 1024) return setProblem("That file is larger than 25 MB.");
    analyze.mutate(
      {
        file: upload,
        ticker: symbol,
        company: company.trim() || symbol,
        fiscalQuarter: `FY${year}${quarter}`,
        callDate,
        useModel: useModel && modelReady,
      },
      {
        onSuccess: (result) => setJob({ jobId: result.job_id, startedAt: Date.now() }),
        onError: (error) => setProblem(error.message),
      },
    );
  }

  function pick(chosen: File | undefined | null) {
    if (!chosen) return;
    const ok = /\.(pdf|txt)$/i.test(chosen.name);
    setProblem(ok ? null : "Choose a PDF or TXT file.");
    setFile(ok ? chosen : null);
  }

  return (
    <div className="mx-auto max-w-[760px] px-6 pb-8 pt-16 sm:pt-20">
      <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
        <motion.p variants={reveal} className="text-eyebrow">
          Analyze a call
        </motion.p>
        <motion.h1 variants={reveal} className="text-display mt-3 text-balance">
          {ticker ? `Analyze ${ticker.toUpperCase()}'s earnings call` : "Analyze any company's earnings call"}
        </motion.h1>
        <motion.p variants={reveal} className="mt-4 text-[19px] leading-[1.45] text-ink-2">
          Upload the call transcript or paste it in. We'll find every analyst question, pair it with management's answer, and label it Answered,
          Partly answered or Dodged, with the quote that proves it. The transcript stays on this computer.
        </motion.p>
      </motion.div>

      <AnimatePresence mode="wait">
        {job ? (
          <motion.div key="progress" className="mt-10" exit={{ opacity: 0 }}>
            <Progress
              job={jobQuery.data}
              startedAt={job.startedAt}
              onRetry={() => {
                setJob(null);
                analyze.reset();
              }}
            />
          </motion.div>
        ) : (
          <motion.form
            key="form"
            onSubmit={submit}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={gentle}
            className="mt-10 grid gap-6 rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-8"
            noValidate
          >
            <div className="grid gap-5 sm:grid-cols-2">
              <Field label="Ticker">
                <input
                  className={`${INPUT} font-semibold uppercase`}
                  value={ticker}
                  onChange={(event) => setTicker(event.target.value.toUpperCase().replace(/[^A-Z.]/g, ""))}
                  placeholder="AAPL"
                  maxLength={10}
                  required
                />
              </Field>
              <Field label="Company name" hint="optional">
                <input className={INPUT} value={company} onChange={(event) => setCompany(event.target.value)} placeholder={ticker || "Apple"} maxLength={80} />
              </Field>
              <Field label="Fiscal quarter" hint="as the company reports it">
                <div className="flex gap-2">
                  <select className={`${INPUT} w-28`} value={quarter} onChange={(event) => setQuarter(event.target.value)} aria-label="Quarter">
                    {["Q1", "Q2", "Q3", "Q4"].map((q) => (
                      <option key={q}>{q}</option>
                    ))}
                  </select>
                  <input
                    className={INPUT}
                    value={year}
                    onChange={(event) => setYear(event.target.value.replace(/\D/g, "").slice(0, 4))}
                    inputMode="numeric"
                    aria-label="Fiscal year"
                    placeholder="2026"
                  />
                </div>
              </Field>
              <Field label="Date of the call">
                <input className={INPUT} type="date" value={callDate} onChange={(event) => setCallDate(event.target.value)} required />
              </Field>
            </div>

            <div>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="text-[14px] font-semibold text-ink">Transcript</span>
                <SegmentedControl<"file" | "paste">
                  label="How to add the transcript"
                  value={mode}
                  onChange={setMode}
                  options={[
                    { value: "file", label: "Upload a file" },
                    { value: "paste", label: "Paste text" },
                  ]}
                />
              </div>
              <AnimatePresence mode="wait" initial={false}>
                {mode === "file" ? (
                  <motion.button
                    key="file"
                    type="button"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.15 }}
                    onClick={() => fileInput.current?.click()}
                    onDragOver={(event) => {
                      event.preventDefault();
                      setDragging(true);
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={(event) => {
                      event.preventDefault();
                      setDragging(false);
                      pick(event.dataTransfer.files?.[0]);
                    }}
                    className={`mt-3 flex min-h-[150px] w-full flex-col items-center justify-center rounded-[18px] border-2 border-dashed px-6 text-center transition-colors ${
                      dragging ? "border-gold bg-gold-tint/50" : file ? "border-answered/40 bg-answered-tint/40" : "border-hairline hover:bg-fill"
                    }`}
                  >
                    {file ? (
                      <>
                        <span className="text-[17px] font-semibold text-ink">{file.name}</span>
                        <span className="mt-1 text-[14px] text-ink-2">{(file.size / 1024).toFixed(0)} KB {"·"} click to choose a different file</span>
                      </>
                    ) : (
                      <>
                        <span className="text-[17px] font-semibold text-ink">Drop the transcript here, or click to choose</span>
                        <span className="mt-1 text-[14px] text-ink-2">PDF or TXT, up to 25 MB. FactSet and Bloomberg transcripts work best.</span>
                      </>
                    )}
                  </motion.button>
                ) : (
                  <motion.textarea
                    key="paste"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.15 }}
                    value={text}
                    onChange={(event) => setText(event.target.value)}
                    placeholder="Paste the full transcript here, including the question-and-answer section."
                    className="mt-3 h-56 w-full resize-y rounded-[18px] bg-surface p-4 text-[15px] leading-[1.5] text-ink ring-1 ring-hairline outline-none placeholder:text-ink-3 focus:ring-2 focus:ring-gold/60"
                    aria-label="Transcript text"
                  />
                )}
              </AnimatePresence>
              <input ref={fileInput} type="file" accept=".pdf,.txt,application/pdf,text/plain" className="hidden" onChange={(event) => pick(event.target.files?.[0])} />
            </div>

            <label className={`flex items-start gap-3 rounded-[16px] p-4 ${modelReady ? "bg-fill" : "bg-partial-tint/50"}`}>
              <input
                type="checkbox"
                className="mt-1 size-4 accent-[#051e39]"
                checked={useModel && modelReady}
                disabled={!modelReady}
                onChange={(event) => setUseModel(event.target.checked)}
              />
              <span>
                <span className="block text-[15px] font-semibold text-ink">Use the AI model ({modelName})</span>
                <span className="block text-[14px] text-ink-2">
                  {modelReady
                    ? "More accurate. Takes about 20 seconds per question. Untick it to use simple keyword rules in a few seconds (rough)."
                    : status.isPending
                      ? "Checking whether the model is running…"
                      : "The model isn't running, so simple keyword rules will be used (rough). Start Ollama to use the model."}
                </span>
              </span>
            </label>

            <AnimatePresence>
              {problem && (
                <motion.p
                  initial={{ opacity: 0, y: -4 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  role="alert"
                  className="rounded-2xl bg-deflected-tint/60 px-4 py-3 text-[15px] text-deflected-ink"
                >
                  {problem}
                </motion.p>
              )}
            </AnimatePresence>

            <div className="flex flex-wrap items-center justify-between gap-4">
              <Link to="/t/NVDA" className="text-[14px] font-medium text-ink-2 hover:text-ink">
                No transcript handy? See the NVIDIA demo {"›"}
              </Link>
              <Button type="submit">{analyze.isPending ? "Uploading…" : "Analyze the call"}</Button>
            </div>
          </motion.form>
        )}
      </AnimatePresence>
    </div>
  );
}
