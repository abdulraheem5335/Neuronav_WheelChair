"use client";
import { AnimatePresence, motion } from "motion/react";
import { EASE } from "./Motion";

/** Sign arrow: up = go, left, right, square = stop. Drawn pointing up and turned. */
export function Arrow({ kind, size = 40 }: { kind: string | null | undefined; size?: number }) {
  const turn = kind === "TURN LEFT" ? -90 : kind === "TURN RIGHT" ? 90 : 0;
  return (
    <svg viewBox="0 0 40 40" width={size} height={size} aria-hidden className="arrow">
      {kind === "STOP" ? <rect x="9" y="9" width="22" height="22" fill="currentColor" />
        : kind ? <path transform={`rotate(${turn} 20 20)`} d="M20 36V7M7.500 19.500 20 7l12.500 12.500" fill="none" stroke="currentColor" strokeWidth="5.500" />
        : <path d="M8 20h24" stroke="currentColor" strokeWidth="5.500" />}
    </svg>
  );
}

/** The overhead sign: shows the current state and swaps its text like a station board. */
export function Board({ id, arrow, title, note, progress }: { id: string | number; arrow: string | null; title: string; note: string; progress?: number }) {
  return (
    <div className="board" role="status" aria-live="off">
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.div key={id} className="board-row" initial={{ y: "70%", opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: "-70%", opacity: 0 }} transition={{ duration: 0.38, ease: EASE }}>
          <span className="board-arrow"><Arrow kind={arrow} size={44} /></span>
          <span><strong>{title}</strong><small>{note}</small></span>
        </motion.div>
      </AnimatePresence>
      <span className="board-progress" style={{ transform: `scaleX(${progress ?? 0})` }} />
    </div>
  );
}
