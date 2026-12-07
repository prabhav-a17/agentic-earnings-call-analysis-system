import { AnimatePresence, motion } from "motion/react";
import { useEffect, useId, useRef, useState } from "react";
import type { SpeakerBasis, SpeakerStatus } from "../api/types";
import { snappy } from "../motion/presets";

export const MANAGEMENT = "Management";
const GUESSES: SpeakerBasis[] = ["addressed", "the other executive", "voice", "only executive"];

export interface Person {
  name: string;
  role: string | null;
  title: string | null;
}

/** What the page shows for a turn: certain, a best guess, labeled by the reader, or unknown. */
export type Shown = "transcript" | "named" | "user" | "guess" | "unknown";

export function shownFor(speaker: string, basis: SpeakerBasis | null | undefined): Shown {
  if (speaker === MANAGEMENT) return "unknown";
  if (basis === "user") return "user";
  if (basis && GUESSES.includes(basis)) return "guess";
  if (basis === "hand-off" || basis === "introduced") return "named";
  return "transcript";
}

export function shownForStatus(status: SpeakerStatus | undefined): Shown {
  return status ?? "transcript";
}

/** "Dana Whitfield (best guess)" / "an unidentified executive" for running text. */
export function speakerText(speaker: string, status: SpeakerStatus | undefined): string {
  if (status === "unknown" || speaker === MANAGEMENT) return "an unidentified executive";
  return status === "guess" ? `${speaker} (best guess)` : speaker;
}

const CHIP: Record<Exclude<Shown, "transcript" | "named">, { text: string; className: string }> = {
  guess: { text: "best guess", className: "border border-dashed border-partial/70 text-partial-ink" },
  unknown: { text: "speaker unknown", className: "bg-fill text-ink-2" },
  user: { text: "named by you", className: "bg-[#eef3f9] text-navy" },
};

/**
 * A speaker's name with how it is known, and (on podcast-sourced calls) a control to say who is
 * really speaking. ``onPick(name)`` saves a label; ``onPick(null)`` removes the reader's label.
 */
export default function SpeakerName({
  name,
  title,
  shown,
  note,
  people,
  editable,
  labeled = false,
  onPick,
  size = "md",
}: {
  name: string;
  title?: string | null;
  shown: Shown;
  note?: string | null;
  people: Person[];
  editable: boolean;
  /** The reader labeled this turn (so "Undo my label" is offered). */
  labeled?: boolean;
  onPick?: (name: string | null) => Promise<unknown>;
  size?: "sm" | "md";
}) {
  const [open, setOpen] = useState(false);
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const panelId = useId();
  const root = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const pick = async (value: string | null) => {
    if (!onPick) return;
    setSaving(true);
    setError(null);
    try {
      await onPick(value);
      setOpen(false);
      setTyped("");
    } catch (failure) {
      setError((failure as Error).message || "Couldn't save that name.");
    } finally {
      setSaving(false);
    }
  };

  const chip = shown === "transcript" || shown === "named" ? null : CHIP[shown];
  const tip = note ?? (shown === "unknown" ? "We couldn't tell which executive was speaking." : undefined);
  const text = size === "sm" ? "text-[11px]" : "text-[12px]";
  const ask = shown === "unknown" || shown === "guess";

  return (
    <span ref={root} className="relative inline-flex flex-wrap items-baseline gap-x-1.5 gap-y-1">
      <span className="font-semibold text-ink" title={tip}>
        {shown === "unknown" ? MANAGEMENT : name}
      </span>
      {title && shown !== "unknown" ? <span className="text-ink-2">({title})</span> : null}
      {chip && (
        <span title={tip} className={`rounded-full px-1.5 py-px font-semibold ${text} ${chip.className}`}>
          {chip.text}
        </span>
      )}
      {editable && onPick && (
        <button
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen(!open)}
          className={`rounded-full px-0.5 py-px font-semibold underline decoration-dotted underline-offset-2 transition-colors ${text} ${
            ask ? "text-gold-dark hover:text-ink" : "text-ink-3 hover:text-ink-2"
          }`}
        >
          {ask ? "Who is this?" : "Change"}
        </button>
      )}
      <AnimatePresence>
        {open && (
          <motion.span
            id={panelId}
            role="dialog"
            aria-label="Who is speaking?"
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={snappy}
            className="absolute left-0 top-full z-30 mt-2 block w-[290px] rounded-2xl bg-surface p-3 text-left font-normal shadow-[0_12px_40px_rgba(15,23,42,0.18)] ring-1 ring-hairline"
          >
            <span className="block px-1 text-[12px] font-semibold uppercase tracking-[0.04em] text-ink-3">Who is speaking?</span>
            {note && <span className="mt-1 block px-1 text-[12px] leading-snug text-ink-2">{note}.</span>}
            <span className="mt-2 grid gap-1">
              {people.map((person) => (
                <button
                  key={person.name}
                  type="button"
                  disabled={saving}
                  onClick={() => pick(person.name)}
                  className={`flex items-baseline justify-between gap-2 rounded-xl px-2.5 py-1.5 text-left text-[14px] transition-colors hover:bg-fill disabled:opacity-50 ${
                    person.name === name && shown !== "unknown" ? "bg-fill font-semibold" : ""
                  }`}
                >
                  <span>{person.name}</span>
                  <span className="text-[12px] text-ink-3">{person.role ?? person.title ?? ""}</span>
                </button>
              ))}
            </span>
            <form
              className="mt-2 flex gap-1.5"
              onSubmit={(event) => {
                event.preventDefault();
                if (typed.trim()) pick(typed.trim());
              }}
            >
              <input
                value={typed}
                onChange={(event) => setTyped(event.target.value)}
                maxLength={80}
                placeholder="Someone else (type a name)"
                aria-label="Someone else's name"
                className="min-w-0 flex-1 rounded-xl bg-canvas px-2.5 py-1.5 text-[14px] outline-none ring-1 ring-hairline focus:ring-navy"
              />
              <button
                type="submit"
                disabled={saving || !typed.trim()}
                className="rounded-xl bg-navy px-3 py-1.5 text-[13px] font-semibold text-white disabled:opacity-40"
              >
                Save
              </button>
            </form>
            <span className="mt-2 flex flex-wrap gap-x-3 gap-y-1 border-t border-hairline/70 px-1 pt-2">
              {shown !== "unknown" && (
                <button type="button" disabled={saving} onClick={() => pick(MANAGEMENT)} className="text-[13px] font-medium text-ink-2 hover:text-ink">
                  Not sure: show “Management”
                </button>
              )}
              {labeled ? (
                <button type="button" disabled={saving} onClick={() => pick(null)} className="text-[13px] font-medium text-ink-2 hover:text-ink">
                  Undo my label
                </button>
              ) : null}
            </span>
            {error && <span className="mt-2 block px-1 text-[12px] text-deflected">{error}</span>}
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  );
}
