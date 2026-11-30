import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { snappy } from "../motion/presets";
import { scrollToId } from "./Charts";

/** A sticky in-page nav that highlights the section on screen (scroll-spy). */
export default function LocalNav({ title, sections }: { title: string; sections: { id: string; label: string }[] }) {
  const reduce = useReducedMotion();
  const [active, setActive] = useState(sections[0]?.id);
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]) setActive(visible[0].target.id);
      },
      { rootMargin: "-35% 0px -55% 0px" },
    );
    sections.forEach((s) => {
      const el = document.getElementById(s.id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, [sections]);
  return (
    <div className="frosted sticky top-13 z-30 border-b border-hairline/60">
      <div className="mx-auto flex h-12 max-w-[1080px] items-center gap-6 px-6">
        <p className="hidden shrink-0 truncate text-[15px] font-semibold tracking-[-0.02em] md:block">{title}</p>
        <nav aria-label="Sections on this page" className="-mx-2 flex flex-1 items-center gap-1 overflow-x-auto md:justify-end">
          {sections.map((s) => (
            <button
              key={s.id}
              onClick={() => scrollToId(s.id, reduce)}
              aria-current={active === s.id ? "true" : undefined}
              className={`relative whitespace-nowrap rounded-full px-3 py-1.5 text-[13px] font-medium transition-colors ${
                active === s.id ? "text-ink" : "text-ink-2 hover:text-ink"
              }`}
            >
              {active === s.id && <motion.span layoutId="local-nav-pill" transition={snappy} className="absolute inset-0 rounded-full bg-fill" />}
              <span className="relative">{s.label}</span>
            </button>
          ))}
        </nav>
      </div>
    </div>
  );
}
