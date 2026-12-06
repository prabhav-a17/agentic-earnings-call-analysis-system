import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import type { BriefFinancials, FinancialRow } from "../api/types";
import { dateLabel, money } from "../format";
import { reveal, stagger } from "../motion/presets";
import { StateCard } from "./primitives";

function change(row: FinancialRow) {
  if (row.change == null) return <span className="text-ink-3">No earlier period to compare</span>;
  const up = row.change >= 0;
  return (
    <span className={up ? "text-answered" : "text-deflected-ink"}>
      {up ? "▲" : "▼"} {Math.abs(row.change * 100).toFixed(1)}%<span className="text-ink-3"> vs the quarter before</span>
    </span>
  );
}

/** Headline SEC figures for the latest reported quarter, with the full list on demand. */
export default function Financials({ f }: { f: BriefFinancials }) {
  const [all, setAll] = useState(false);
  if (!f.available)
    return <StateCard title="No SEC figures for this company">We couldn't find quarterly figures for it in SEC filings.</StateCard>;
  const live = (f.source ?? "").includes("live");
  return (
    <>
      <p className="mb-4 text-[15px] text-ink-2">
        Latest quarter in SEC filings{live ? "" : " in our snapshot"}: ended <span className="font-semibold text-ink">{dateLabel(f.latest_period_end)}</span>.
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
                    <td className="px-4 py-2.5">{change(row)}</td>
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
