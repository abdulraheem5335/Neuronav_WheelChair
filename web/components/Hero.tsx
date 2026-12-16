"use client";
import Link from "next/link";
import { motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import data from "@/public/data/replay.json";
import { sure } from "@/lib/format";
import type { Command, Route, TraceRow } from "@/lib/types";
import { Board } from "./Board";
import { Floorplan } from "./Floorplan";
import { Lines } from "./Motion";
import { usePlayback } from "./usePlayback";

const route = data.route as unknown as Route, trace = data.trace as unknown as TraceRow[], log = data.commands as unknown as Command[];
const SPEED = 5;

export function Hero() {
  const box = useRef<HTMLElement>(null);
  const seen = useRef(true);
  const [wide, setWide] = useState(true);
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => { seen.current = e.isIntersecting; });
    if (box.current) io.observe(box.current);
    const m = matchMedia("(min-width: 900px)");
    const on = () => setWide(m.matches);
    on(); m.addEventListener("change", on);
    return () => { io.disconnect(); m.removeEventListener("change", on); };
  }, []);
  const visible = useCallback(() => seen.current, []);
  const { prompt, done, progress, sample } = usePlayback(trace, log, SPEED, true, visible);
  const last = log[done];
  const sign = prompt
    ? { id: `p${prompt.prompt}`, arrow: null, title: "Where to?", note: `The user imagines: ${prompt.wanted}` }
    : last ? { id: `c${done}`, arrow: last.result === "ISSUED" ? last.command : null, title: last.result === "ISSUED" ? sentence(last.command) : "Not moving on that", note: last.result === "ISSUED" ? `${sure(last)} sure` : sentence(last.reason) }
    : { id: "start", arrow: null, title: "Parked", note: "Waiting for the user" };
  return (
    <section className="hero" ref={box}>
      <motion.div className="hero-map" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 1.2 }}>
        <Floorplan route={route} sample={sample} follow={wide ? FOLLOW_WIDE : FOLLOW_SMALL} span={wide ? 31 : 15} label={`Floor plan replay of a recorded simulation run with user ${data.subject}`} />
      </motion.div>
      <div className="wrap hero-text">
        <Lines as="h1" text={["Steer a", "wheelchair", "by thought"]} delay={0.1} />
        <motion.p initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.5 }}>
          Imagine a movement. Six models read it, a camera checks the way, and the chair goes only when it is sure.
        </motion.p>
        <motion.div className="actions" initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.62 }}>
          <Link className="button" href="/live">Open the live run</Link>
          <Link className="link" href="/technology">How it works</Link>
        </motion.div>
      </div>
      <div className="hero-board">
        <Board {...sign} progress={progress} />
        <p>Replay of a recorded simulation run, {SPEED}x speed</p>
      </div>
    </section>
  );
}

const FOLLOW_WIDE: [number, number] = [0.7, 0.56], FOLLOW_SMALL: [number, number] = [0.5, 0.45];
const sentence = (s: string | null) => (s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : "");
