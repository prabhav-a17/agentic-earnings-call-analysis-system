import type { Transition, Variants } from "motion/react";

// Short, firm springs for controls; softer ones for content arriving on screen.
export const snappy: Transition = { type: "spring", stiffness: 420, damping: 38, mass: 0.8 };
export const gentle: Transition = { type: "spring", stiffness: 160, damping: 26, mass: 1 };
export const easeOut = [0.22, 1, 0.36, 1] as const;

export const reveal: Variants = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0, transition: gentle },
};

export const fade: Variants = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: { duration: 0.35, ease: easeOut } },
};

export function stagger(gap = 0.06, delay = 0): Variants {
  return { hidden: {}, show: { transition: { staggerChildren: gap, delayChildren: delay } } };
}
