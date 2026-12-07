import { AnimatePresence, motion } from "motion/react";
import { Link, NavLink, Outlet, ScrollRestoration, useLocation } from "react-router-dom";
import { useBriefStatus, useStatus } from "../api/client";
import { easeOut } from "../motion/presets";

function BrandMark() {
  return (
    <svg viewBox="0 0 32 32" className="size-7" aria-hidden>
      <rect width="32" height="32" rx="8" fill="#051E39" />
      <path d="M9 11h14M9 16h10M9 21h7" stroke="#B39051" strokeWidth="2.6" strokeLinecap="round" />
    </svg>
  );
}

function StatusPill() {
  const { data, error, isPending } = useBriefStatus();
  let dot = "bg-ink-3";
  let text = "Checking Llama\u2026";
  let title = "";
  if (error) {
    dot = "bg-deflected";
    text = "Server offline";
    title = "Start it with: python scripts/run_review_app.py";
  } else if (!isPending && data) {
    if (data.ollama.running && data.ollama.model_available) {
      dot = "bg-answered";
      text = `${data.notes_model} ready`;
      title = "Short notes are written live by the local Llama model.";
    } else {
      dot = "bg-partial";
      text = data.ollama.running ? "Llama not downloaded" : "Llama offline";
      title = "Pages still work: saved notes or plain template notes are shown.";
    }
  }
  return (
    <span title={title} className="inline-flex items-center gap-2 whitespace-nowrap rounded-full bg-fill px-2.5 py-1 text-[12px] font-medium text-ink-2 sm:px-3">
      <span className={`size-1.5 rounded-full ${dot}`} aria-hidden />
      <span className="sr-only sm:not-sr-only">{text}</span>
    </span>
  );
}

function Nav() {
  const link = ({ isActive }: { isActive: boolean }) =>
    `text-[13px] font-medium transition-colors ${isActive ? "text-ink" : "text-ink-2 hover:text-ink"}`;
  return (
    <header className="frosted sticky top-0 z-40 border-b border-hairline/60">
      <nav className="mx-auto flex h-13 max-w-[1080px] items-center justify-between px-6" aria-label="Main">
        <Link to="/" className="flex items-center gap-2.5" aria-label="Callroom home">
          <BrandMark />
          <span className="whitespace-nowrap text-[15px] font-semibold tracking-[-0.02em]">Callroom</span>
        </Link>
        <div className="flex items-center gap-4 sm:gap-6">
          <NavLink to="/" end className={link}>
            Companies
          </NavLink>
          <NavLink to="/analyze" className={link}>
            <span className="whitespace-nowrap">Analyze a call</span>
          </NavLink>
          <StatusPill />
        </div>
      </nav>
    </header>
  );
}

function OfflineBanner() {
  const { error, refetch } = useStatus();
  return (
    <AnimatePresence>
      {error && (
        <motion.div
          initial={{ opacity: 0, y: -12 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -12 }}
          transition={{ duration: 0.3, ease: easeOut }}
          role="alert"
          className="sticky top-13 z-30 border-b border-deflected/20 bg-deflected-tint"
        >
          <div className="mx-auto flex max-w-[1080px] items-center justify-between gap-4 px-6 py-2.5 text-[14px]">
            <span>
              <strong className="font-semibold">Can't reach the local server at 127.0.0.1:8000.</strong>{" "}
              <span className="text-ink-2">Start it with python scripts/run_review_app.py.</span>
            </span>
            <button onClick={() => refetch()} className="font-semibold text-deflected-ink hover:underline">
              Try again
            </button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export default function Shell() {
  const location = useLocation();
  return (
    <div className="min-h-dvh">
      <Nav />
      <OfflineBanner />
      <AnimatePresence mode="wait" initial={false}>
        <motion.main
          key={location.pathname}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.28, ease: easeOut }}
        >
          <Outlet />
        </motion.main>
      </AnimatePresence>
      <footer className="mx-auto max-w-[1080px] px-6 pb-12 pt-20">
        <div className="border-t border-hairline/70 pt-5 text-[12px] leading-relaxed text-ink-3">
          Not investment advice. Q&A verdicts come from a local open-source model and the short notes from Llama 3.1, both run on this computer;
          they can be wrong. Every quote is checked word for word against the transcript, and nothing on the page is simulated. MGT 8803, AI for
          Finance, Georgia Tech.
        </div>
      </footer>
      <ScrollRestoration />
    </div>
  );
}
