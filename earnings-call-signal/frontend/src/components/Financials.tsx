import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import type { BriefFinancials, FinancialRow } from "../api/types";
import { dateLabel, money } from "../format";
import { reveal, stagger } from "../motion/presets";
import { StateCard } from "./primitives";

function arrow(x: number) {
  const v = x * 100;
  const text = Math.abs(v).toFixed(Math.abs(v) < 1 ? 2 : 1);
  return Number(text) === 0 ? "0%" : `${v > 0 ? "▲" : "▼"} ${text}%`;
}

function change(row: FinancialRow, compact = false) {
  const lines = [
    row.change_yoy != null ? { x: row.change_yoy, what: "vs a year earlier" } : null,
    row.change != null ? { x: row.change, what: "vs the quarter before" } : null,
  ].filter((v): v is { x: number; what: string } => v != null);
  if (!lines.length) return <span className="text-ink-3">No earlier quarter to compare</span>;
  return (
    <span className={compact ? "" : "grid gap-0.5"}>
      {lines.map((l) => (
        <span key={l.what} className={`${l.x >= 0 ? "text-answered" : "text-deflected-ink"} ${compact ? "mr-3" : ""}`}>
          {arrow(l.x)}
          <span className="text-ink-3"> {l.what}</span>
        </span>
      ))}
    </span>
  );
}

/** Headline SEC figures for the latest reported quarter, with the full list on demand. */
export default function Financials({ f, months = null }: { f: BriefFinancials; months?: string | null }) {
  const [all, setAll] = useState(false);
  if (!f.available)
    return <StateCard title="No SEC figures for this company">We couldn't find quarterly figures for it in SEC filings.</StateCard>;
  const live = (f.source ?? "").includes("EDGAR");
  return (
    <>
      <p className="mb-4 text-[15px] text-ink-2">
        {f.stale ? (
          <>
            This call covers {months ?? "a later quarter"}, which isn't in {live ? "SEC filings" : "our SEC snapshot"} yet. The latest quarter there ended{" "}
            <span className="font-semibold text-ink">{dateLabel(f.latest_period_end)}</span>.
          </>
        ) : (
          <>
            Quarter ended <span className="font-semibold text-ink">{dateLabel(f.latest_period_end)}</span>, from SEC filings.
          </>
        )}
      </p>
      <motion.div
        variants={stagger(0.06)}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: "-40px" }}
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4"
      >
        {f.headline.map((row) => (
          <motion.div key={row.metric} variants={reveal} className="rounded-[var(--radius-tile)] bg-surface p-5 ring-1 ring-hairline/60">
            <p className="text-[13px] font-medium text-ink-2">{row.metric.replace(" (loss)", "")}</p>
            <p className="mt-2 text-[34px] font-semibold leading-none tracking-[-0.035em] tabular-nums">{money(row.value, row.unit)}</p>
            <p className="mt-2 text-[13px]">{change(row)}</p>
            {row.derived && <p className="mt-1.5 text-[11.5px] text-ink-3">Full year minus the first nine months (the 10-K reports only the year)</p>}
          </motion.div>
        ))}
      </motion.div>
      <button onClick={() => setAll((v) => !v)} aria-expanded={all} className="mt-4 text-[14px] font-semibold text-gold-dark hover:underline">
        {all ? "Hide the full list" : `See every reported figure (${f.all.length})`}
      </button>
      <AnimatePresence initial={false}>
        {all && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="mt-3 overflow-x-auto rounded-[var(--radius-tile)] bg-surface ring-1 ring-hairline/60"
          >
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
                    <td className="px-4 py-2.5">{change(row, true)}</td>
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
      <p className="mt-3 text-[12px] text-ink-3">
        {f.source}. {live ? "Fetched" : "Snapshot taken"} {dateLabel(f.snapshot_at)}.
      </p>
    </>
  );
}
