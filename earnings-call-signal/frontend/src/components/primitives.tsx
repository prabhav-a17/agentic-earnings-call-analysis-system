import { animate, motion, useInView, useMotionValue, useReducedMotion } from "motion/react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type { Verdict } from "../api/types";
import { VERDICT_LABEL } from "../format";
import { easeOut, snappy } from "../motion/presets";

/* ---------- Verdict chip ---------- */
const CHIP: Record<Verdict, string> = {
  answered: "bg-answered text-white",
  partial: "bg-partial text-navy",
  deflected: "bg-deflected text-white",
};

export function VerdictChip({ verdict, size = "md" }: { verdict: Verdict; size?: "sm" | "md" }) {
  return (
    <span
      className={`inline-flex items-center rounded-full font-semibold tracking-[-0.01em] ${CHIP[verdict]} ${
        size === "sm" ? "px-2 py-0.5 text-[11px]" : "px-2.5 py-1 text-[12px]"
      }`}
    >
      {VERDICT_LABEL[verdict]}
    </span>
  );
}

export function VerdictDot({ verdict }: { verdict: Verdict }) {
  const color = { answered: "bg-answered", partial: "bg-partial", deflected: "bg-deflected" }[verdict];
  return <span aria-hidden className={`inline-block size-2 shrink-0 rounded-full ${color}`} />;
}

/* ---------- Verdict bar: one strip, revealed with a transform ---------- */
export function VerdictBar({
  answered,
  partial,
  deflected,
  height = 6,
  delay = 0,
}: {
  answered: number;
  partial: number;
  deflected: number;
  height?: number;
  delay?: number;
}) {
  const total = Math.max(1, answered + partial + deflected);
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-40px" });
  const label = `${answered} answered, ${partial} partial, ${deflected} deflected`;
  return (
    <div ref={ref} role="img" aria-label={label} className="w-full overflow-hidden rounded-full bg-fill" style={{ height }}>
      <motion.div
        className="flex h-full w-full origin-left"
        initial={{ scaleX: 0 }}
        animate={inView ? { scaleX: 1 } : undefined}
        transition={{ duration: 0.9, ease: easeOut, delay }}
      >
        <span className="h-full bg-answered" style={{ width: `${(answered / total) * 100}%` }} />
        <span className="h-full bg-partial" style={{ width: `${(partial / total) * 100}%` }} />
        <span className="h-full bg-deflected" style={{ width: `${(deflected / total) * 100}%` }} />
      </motion.div>
    </div>
  );
}

/* ---------- Count-up number (starts when visible; instant with reduced motion) ---------- */
export function CountUp({ value, format = (v) => Math.round(v).toString() }: { value: number; format?: (v: number) => string }) {
  const reduce = useReducedMotion();
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, margin: "-20px" });
  const motionValue = useMotionValue(reduce ? value : 0);
  const [text, setText] = useState(format(reduce ? value : 0));
  useEffect(() => {
    if (reduce) {
      setText(format(value));
      return;
    }
    if (!inView) return;
    const unsubscribe = motionValue.on("change", (v) => setText(format(v)));
    const controls = animate(motionValue, value, { duration: 1.1, ease: easeOut });
    return () => {
      controls.stop();
      unsubscribe();
    };
  }, [inView, value, reduce]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <span ref={ref} className="tabular-nums">
      {text}
    </span>
  );
}

/* ---------- Segmented control with a sliding highlight ---------- */
export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: { value: T; label: string; count?: number }[];
  value: T;
  onChange: (value: T) => void;
  label: string;
}) {
  const id = useId();
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-full bg-fill p-1">
      {options.map((option) => {
        const active = option.value === value;
        return (
          <button
            key={option.value}
            role="radio"
            aria-checked={active}
            onClick={() => onChange(option.value)}
            className={`relative rounded-full px-4 py-1.5 text-[14px] font-medium transition-colors duration-200 ${
              active ? "text-ink" : "text-ink-2 hover:text-ink"
            }`}
          >
            {active && (
              <motion.span
                layoutId={`seg-${id}`}
                transition={snappy}
                className="absolute inset-0 rounded-full bg-surface shadow-[0_1px_3px_rgba(0,0,0,0.12),0_1px_1px_rgba(0,0,0,0.04)]"
              />
            )}
            <span className="relative">
              {option.label}
              {option.count != null && <span className="ml-1.5 tabular-nums text-ink-3">{option.count}</span>}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/* ---------- Skeleton block ---------- */
export function Skeleton({ className = "" }: { className?: string }) {
  return <div aria-hidden className={`skeleton ${className}`} />;
}

/* ---------- Error and empty states ---------- */
export function StateCard({
  tone = "neutral",
  title,
  children,
  action,
}: {
  tone?: "neutral" | "error";
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: easeOut }}
      role={tone === "error" ? "alert" : "status"}
      className={`mx-auto max-w-xl rounded-[var(--radius-card)] border p-8 text-center ${
        tone === "error" ? "border-deflected/25 bg-deflected-tint/50" : "border-hairline/70 bg-surface"
      }`}
    >
      <p className="text-[21px] font-semibold tracking-[-0.02em]">{title}</p>
      {children && <div className="mt-2 text-[15px] text-ink-2">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </motion.div>
  );
}

export function Button({
  children,
  onClick,
  variant = "primary",
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "primary" | "secondary";
  type?: "button" | "submit";
}) {
  return (
    <motion.button
      type={type}
      onClick={onClick}
      whileTap={{ scale: 0.97 }}
      transition={snappy}
      className={
        variant === "primary"
          ? "rounded-full bg-gold px-5 py-2.5 text-[15px] font-semibold text-navy hover:bg-[#a5843f]"
          : "rounded-full bg-fill px-5 py-2.5 text-[15px] font-semibold text-ink hover:bg-[#ebebef]"
      }
    >
      {children}
    </motion.button>
  );
}

const PILL = {
  primary: "inline-block rounded-full bg-gold px-5 py-2.5 text-[15px] font-semibold text-navy hover:bg-[#a5843f]",
  secondary: "inline-block rounded-full bg-fill px-5 py-2.5 text-[15px] font-semibold text-ink hover:bg-[#ebebef]",
};
const MotionLink = motion.create(Link);

/** A link that looks like a button (no button nested inside a link). */
export function PillLink({ to, children, variant = "primary" }: { to: string; children: ReactNode; variant?: "primary" | "secondary" }) {
  return (
    <MotionLink to={to} whileTap={{ scale: 0.97 }} transition={snappy} className={PILL[variant]}>
      {children}
    </MotionLink>
  );
}

export function PillAnchor({ href, children, variant = "secondary" }: { href: string; children: ReactNode; variant?: "primary" | "secondary" }) {
  return (
    <motion.a href={href} whileTap={{ scale: 0.97 }} transition={snappy} className={PILL[variant]}>
      {children}
    </motion.a>
  );
}

export function Code({ children }: { children: ReactNode }) {
  return <code className="rounded-md bg-fill px-1.5 py-0.5 font-mono text-[13px] text-ink">{children}</code>;
}
