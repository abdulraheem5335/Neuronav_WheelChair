"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import type { Sample } from "./Floorplan";
import type { Command, LogLine, TraceRow } from "@/lib/types";

const PROMPT = 4.5;

/** Plays a recorded run. Returns sample() for the floor plan and the log line / prompt that is current. */
export function usePlayback(trace: TraceRow[], log: LogLine[], speed: number, playing: boolean, visible: () => boolean = () => true) {
  const t = useRef(0), i = useRef(0);
  const xy = useRef<number[][]>([]);
  const end = trace[trace.length - 1][0];
  const [ui, setUi] = useState({ t: 0, done: -1, prompt: null as Command | null, progress: 0 });
  useEffect(() => { xy.current = trace.map((r) => [r[1], r[2]]); t.current = 0; i.current = 0; }, [trace]);
  useEffect(() => {
    let raf = 0, last = performance.now(), shown = 0;
    const frame = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (playing && visible()) t.current = t.current > end + 2.5 * speed ? 0 : t.current + dt * speed;
      if (now - shown > 90) {
        shown = now;
        const T = t.current;
        let done = -1;
        log.forEach((c, k) => { if (c.t <= T) done = k; });
        const prompt = log.find((c): c is Command => c.kind === "command" && !!c.votes && T >= c.t - PROMPT && T < c.t) ?? null;
        setUi({ t: Math.min(T, end), done, prompt, progress: prompt ? (T - prompt.t + PROMPT) / PROMPT : 0 });
      }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, log, end, visible]);
  const asking = useRef(false);
  useEffect(() => { asking.current = !!ui.prompt; });
  const sample = useCallback((): Sample => {
    const T = Math.min(t.current, end);
    if (trace[i.current] === undefined || trace[i.current][0] > T) i.current = 0;
    while (i.current < trace.length - 2 && trace[i.current + 1][0] <= T) i.current++;
    const a = trace[i.current], b = trace[i.current + 1] ?? a;
    const f = b[0] > a[0] ? Math.min(1, (T - a[0]) / (b[0] - a[0])) : 0;
    return { x: a[1] + (b[1] - a[1]) * f, y: a[2] + (b[2] - a[2]) * f, yaw: a[3], trail: xy.current, n: i.current + 1, asking: asking.current };
  }, [trace, end]);
  const seek = useCallback((v: number) => { t.current = v; }, []);
  return { ...ui, end, sample, seek };
}
