import { AnimatePresence, motion } from "motion/react";
import { useDeferredValue, useId, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useCompanies } from "../api/client";
import type { CompanyHit } from "../api/types";
import { easeOut } from "../motion/presets";

function SearchIcon() {
  return (
    <svg viewBox="0 0 20 20" className="size-5 shrink-0 text-ink-3" aria-hidden>
      <circle cx="9" cy="9" r="6.2" fill="none" stroke="currentColor" strokeWidth="1.9" />
      <path d="M13.6 13.6L18 18" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
    </svg>
  );
}

/** Search every S&P 500 company (plus any uploaded ticker). Every result opens a company page. */
export default function TickerSearch({ autoFocus = false, showSuggestions = true }: { autoFocus?: boolean; showSuggestions?: boolean }) {
  const navigate = useNavigate();
  const listId = useId();
  const [query, setQuery] = useState("");
  const deferred = useDeferredValue(query.trim());
  const [active, setActive] = useState(0);
  const [focused, setFocused] = useState(false);
  const { data: hits = [], isFetching } = useCompanies(deferred);
  const { data: suggested = [] } = useCompanies("");

  const q = query.trim().toUpperCase();
  const tickerish = /^[A-Z][A-Z.]{0,9}$/.test(q);
  const options: (CompanyHit & { custom?: boolean })[] = q
    ? [...hits, ...(tickerish && !hits.some((h) => h.ticker === q) ? [{ ticker: q, name: `Look up ${q}`, sector: null, analyzed: false, calls: 0, custom: true }] : [])]
    : [];
  const open = focused && q.length > 0;
  const current = options[Math.min(active, options.length - 1)];

  function go(ticker: string | undefined) {
    if (!ticker) return;
    setQuery("");
    navigate(`/t/${encodeURIComponent(ticker)}`);
  }

  return (
    <div className="relative text-left">
      <form
        role="search"
        onSubmit={(event) => {
          event.preventDefault();
          go(current?.ticker);
        }}
        className="flex h-16 items-center gap-3 rounded-[20px] bg-surface px-5 shadow-[var(--shadow-float)] ring-1 ring-hairline/70 transition-shadow focus-within:ring-2 focus-within:ring-gold/60"
      >
        <SearchIcon />
        <input
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setActive(0);
          }}
          onFocus={() => setFocused(true)}
          onBlur={() => setTimeout(() => setFocused(false), 120)}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown") {
              event.preventDefault();
              setActive((i) => Math.min(i + 1, options.length - 1));
            } else if (event.key === "ArrowUp") {
              event.preventDefault();
              setActive((i) => Math.max(i - 1, 0));
            } else if (event.key === "Escape") {
              setQuery("");
            }
          }}
          autoFocus={autoFocus}
          role="combobox"
          aria-expanded={open && options.length > 0}
          aria-controls={listId}
          aria-activedescendant={open && current ? `${listId}-${current.ticker}` : undefined}
          aria-label="Search any S&P 500 company by ticker or name"
          placeholder="Search any S&P 500 company, like NVDA or Apple"
          autoComplete="off"
          spellCheck={false}
          className="h-full min-w-0 flex-1 bg-transparent text-[20px] font-medium tracking-[-0.02em] text-ink outline-none placeholder:font-normal placeholder:text-ink-3"
        />
        <button type="submit" disabled={!current} className="shrink-0 rounded-full bg-navy px-4 py-2 text-[14px] font-semibold text-white transition-opacity disabled:opacity-30">
          Go
        </button>
      </form>

      <AnimatePresence>
        {open && (
          <motion.ul
            id={listId}
            role="listbox"
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.18, ease: easeOut }}
            className="absolute inset-x-0 top-[calc(100%+8px)] z-30 overflow-hidden rounded-[18px] bg-surface p-1.5 shadow-[var(--shadow-float)] ring-1 ring-hairline/70"
          >
            {options.length === 0 ? (
              <li className="px-4 py-3 text-[15px] text-ink-2">{isFetching ? "Searching…" : `No company matches “${query.trim()}”.`}</li>
            ) : (
              options.map((option, i) => (
                <li
                  key={option.ticker + (option.custom ? "-custom" : "")}
                  id={`${listId}-${option.ticker}`}
                  role="option"
                  aria-selected={i === active}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => go(option.ticker)}
                  onMouseEnter={() => setActive(i)}
                  className={`flex cursor-pointer items-center justify-between gap-4 rounded-[12px] px-4 py-2.5 ${i === active ? "bg-fill" : ""}`}
                >
                  <span className="min-w-0">
                    <span className="block truncate text-[16px] font-semibold text-ink">
                      {option.custom ? option.name : `${option.ticker} · ${option.name}`}
                    </span>
                    <span className="block truncate text-[13px] text-ink-2">
                      {option.analyzed ? `${option.calls} ${option.calls === 1 ? "call" : "calls"} analyzed` : option.custom ? "Not in the S&P 500 list: sample page" : option.sector ?? "S&P 500"}
                    </span>
                  </span>
                  {option.analyzed ? (
                    <span className="shrink-0 rounded-full bg-answered-tint px-2 py-0.5 text-[11px] font-semibold text-answered">Live data</span>
                  ) : (
                    <span className="shrink-0 rounded-full border border-dashed border-ink-3/60 px-2 py-0.5 text-[11px] font-semibold text-ink-3">Sample</span>
                  )}
                </li>
              ))
            )}
          </motion.ul>
        )}
      </AnimatePresence>

      {showSuggestions && (
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-[14px]">
          <span className="text-ink-2">Try:</span>
          {suggested
            .filter((c) => c.analyzed)
            .slice(0, 3)
            .map((c) => (
              <button
                key={c.ticker}
                onClick={() => go(c.ticker)}
                className="rounded-full bg-surface px-3 py-1 font-semibold text-ink ring-1 ring-hairline/70 transition-colors hover:bg-fill"
              >
                {c.ticker} <span className="font-normal text-answered">{"·"} live demo</span>
              </button>
            ))}
          {["AAPL", "MSFT", "JPM"].map((t) => (
            <button key={t} onClick={() => go(t)} className="rounded-full bg-surface px-3 py-1 font-semibold text-ink-2 ring-1 ring-hairline/70 transition-colors hover:bg-fill">
              {t}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
