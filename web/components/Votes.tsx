"use client";
import { motion } from "motion/react";
import { MODEL, pct } from "@/lib/format";
import type { Votes as V } from "@/lib/types";

const COLS = ["Left", "Right", "Feet", "Tongue"];
const NAMES = ["CSP+LDA", "EEGNet", "ShallowConvNet", "EEGTCNet", "ATCNet", "TCFormer"];

/** One row per model, one dot per movement. Dot area = probability; the model's choice is filled. */
export function Votes({ votes, stagger = 0.04 }: { votes: V | null | undefined; stagger?: number }) {
  const rows = votes ? Object.keys(votes) : NAMES;
  return (
    <table className="votes">
      <thead><tr><th scope="col"><span className="sr">Model</span></th>{COLS.map((c) => <th key={c} scope="col">{c}</th>)}</tr></thead>
      <tbody>
        {rows.map((m, r) => {
          const v = votes?.[m] ?? [0, 0, 0, 0];
          const top = Math.max(...v);
          return (
            <tr key={m}>
              <th scope="row">{MODEL[m] ?? m}</th>
              {v.map((p, i) => (
                <td key={i} title={`${MODEL[m] ?? m}, ${COLS[i].toLowerCase()}: ${pct(p)}`}>
                  <span className="vote">
                    <motion.i data-top={votes && p === top ? "" : undefined} initial={{ scale: 0 }} animate={{ scale: Math.max(0.12, Math.sqrt(p)) }} transition={{ duration: 0.45, delay: r * stagger }} />
                  </span>
                  <span className="sr">{pct(p)}</span>
                </td>
              ))}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
