"use client";
import { motion } from "motion/react";
import { Arrow } from "./Board";
import { Lines } from "./Motion";

const SIGNS = [
  ["GO", "Go, or go straight", "Imagine moving both feet", { y: -8 }],
  ["TURN LEFT", "Turn left", "Imagine moving your left hand", { x: -8 }],
  ["TURN RIGHT", "Turn right", "Imagine moving your right hand", { x: 8 }],
  ["STOP", "Stop", "Imagine moving your tongue", { scale: 0.82 }],
] as const;

export function Signs() {
  return (
    <section className="signs">
      <div className="wrap">
        <Lines text={["Four movements,", "four commands"]} />
        <motion.ul initial="off" whileInView="on" viewport={{ once: true, amount: 0.3 }} transition={{ staggerChildren: 0.1 }}>
          {SIGNS.map(([k, name, how, move]) => (
            <motion.li key={k} variants={{ off: { opacity: 0, x: -40 }, on: { opacity: 1, x: 0 } }} whileHover="hover">
              <motion.span className="tile" variants={{ hover: move }} transition={{ type: "spring", stiffness: 400, damping: 14 }}><Arrow kind={k} size={54} /></motion.span>
              <strong>{name}</strong><span>{how}</span>
            </motion.li>
          ))}
        </motion.ul>
        <p>Imagine nothing and the chair gets no new command: parked, it stays parked; at a junction, it stops and waits.</p>
      </div>
    </section>
  );
}
