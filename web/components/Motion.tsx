"use client";
import { MotionConfig, motion } from "motion/react";

export const EASE = [0.2, 0.7, 0.1, 1] as const;

export function Motion({ children }: { children: React.ReactNode }) {
  return <MotionConfig reducedMotion="user" transition={{ duration: 0.7, ease: EASE }}>{children}</MotionConfig>;
}

/** A headline that rises line by line from behind its baseline. */
export function Lines({ text, as = "h2", className, delay = 0 }: { text: string[]; as?: "h1" | "h2"; className?: string; delay?: number }) {
  const Tag = motion[as];
  return (
    <Tag className={className} initial="off" whileInView="on" viewport={{ once: true, amount: 0.5 }} transition={{ staggerChildren: 0.09, delayChildren: delay }}>
      {text.map((l) => (
        <span className="line" key={l}><motion.span variants={{ off: { y: "108%" }, on: { y: 0 } }}>{l} </motion.span></span>
      ))}
    </Tag>
  );
}
