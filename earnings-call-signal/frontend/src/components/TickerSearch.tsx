import { AnimatePresence, motion } from "motion/react";
import { useId, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useCalls } from "../api/client";
import { plural } from "../format";
import { companies } from "../insights";
import { easeOut } from "../motion/presets";

interface Option {
  key: string;
  to: string;
  title: string;
  sub: string;
  kind: "company" | "analyze";
}

function SearchIcon() {
  return (
    <svg viewBox="0 0 20 20" className="size-5 shrink-0 text-ink-3" aria-hidden>
      <circle cx="9" cy="9" r="6.2" fill="none" stroke="currentColor" strokeWidth="1.9" />
      <path d="M13.6 13.6L18 18" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
    </svg>
  );
}

/**
 * Type any ticker. Companies already analyzed open their page; anything else goes to the upload
 * page with the ticker filled in.
 */
export default function TickerSearch({ autoFocus = false, showSuggestions = true }: { autoFocus?: boolean; showSuggestions?: boolean }) {
  const navigate = useNavigate();
  const listId = useId();
  const { data: index } = useCalls();
  const known = useMemo(() => companies(index), [index]);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const [focused, setFocused] = useState(false);

  const q = query.trim().toUpperCase();
  const tickerish = /^[A-Z.]{1,10}$/.test(q);
  const matches = q ? known.filter((c) => c.ticker.startsWith(q) || c.company.toUpperCase().includes(q)) : [];
  const exact = known.find((c) => c.ticker === q);
  const options: Option[] = [
    ...matches.map((c) => ({
      key: c.ticker,
      to: `/t/${c.ticker}`,
      title: `${c.company} (${c.ticker})`,
      sub: `${plural(c.calls.length, "call")} already analyzed`,
      kind: "company" as const,
    })),
    ...(q && tickerish && !exact
      ? [{ key: `analyze-${q}`, to: `/analyze?ticker=${encodeURIComponent(q)}`, title: `Analyze ${q}`, sub: "Not analyzed yet. Upload its earnings call transcript.", kind: "analyze" as const }]
      : []),
  ];
  const open = focused && q.length > 0;
  const current = options[Math.min(active, options.length - 1)];

  function go(option: Option | undefined) {
    if (!option) return;
    setQuery("");
    navigate(option.to);
  }

  return (
    <div className="relative text-left">
      <form
        role="search"
        onSubmit={(event) => {
          event.preventDefault();
          go(current);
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
          aria-activedescendant={open && current ? `${listId}-${current.key}` : undefined}
          aria-label="Ticker or company"
          placeholder="Type a ticker, like NVDA or AAPL"
          autoComplete="off"
          spellCheck={false}
          className="h-full min-w-0 flex-1 bg-transparent text-[21px] font-medium tracking-[-0.02em] text-ink outline-none placeholder:font-normal placeholder:text-ink-3"
        />
        <button
          type="submit"
          disabled={!current}
          className="shrink-0 rounded-full bg-navy px-4 py-2 text-[14px] font-semibold text-white transition-opacity disabled:opacity-30"
        >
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
            className="absolute inset-x-0 top-[calc(100%+8px)] z-20 overflow-hidden rounded-[18px] bg-surface p-1.5 shadow-[var(--shadow-float)] ring-1 ring-hairline/70"
          >
            {options.length === 0 ? (
              <li className="px-4 py-3 text-[15px] text-ink-2">No company called {"“"}{query.trim()}{"”"} yet. Type its ticker (letters only) to analyze it.</li>
            ) : (
              options.map((option, i) => (
                <li
                  key={option.key}
                  id={`${listId}-${option.key}`}
                  role="option"
                  aria-selected={i === active}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => go(option)}
                  onMouseEnter={() => setActive(i)}
                  className={`flex cursor-pointer items-center justify-between gap-4 rounded-[12px] px-4 py-3 ${i === active ? "bg-fill" : ""}`}
                >
                  <span>
                    <span className="block text-[16px] font-semibold text-ink">{option.title}</span>
                    <span className="block text-[13px] text-ink-2">{option.sub}</span>
                  </span>
                  <span className={`text-[13px] font-semibold ${option.kind === "analyze" ? "text-gold-dark" : "text-ink-3"}`}>
                    {option.kind === "analyze" ? "Upload ›" : "Open ›"}
                  </span>
                </li>
              ))
            )}
          </motion.ul>
        )}
      </AnimatePresence>

      {showSuggestions && known.length > 0 && (
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-[14px]">
          <span className="text-ink-2">Ready to explore:</span>
          {known.slice(0, 6).map((c) => (
            <button
              key={c.ticker}
              onClick={() => navigate(`/t/${c.ticker}`)}
              className="rounded-full bg-surface px-3 py-1 font-semibold text-ink ring-1 ring-hairline/70 transition-colors hover:bg-fill"
            >
              {c.ticker} <span className="font-normal text-ink-2">{"·"} {plural(c.calls.length, "call")}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
