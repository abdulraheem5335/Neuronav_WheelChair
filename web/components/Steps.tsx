"use client";
import { AnimatePresence, motion, useInView, useScroll, useSpring, useTransform } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import trial from "@/public/data/trial.json";
import { pct } from "@/lib/format";
import replay from "@/public/data/replay.json";
import type { Route, TraceRow } from "@/lib/types";
import { Board } from "./Board";
import { Floorplan } from "./Floorplan";
import { EASE } from "./Motion";
import { Votes } from "./Votes";

const d = trial.decision;
const STEPS = [
  ["The chair asks", "It needs a direction when it is parked and from eight metres before a junction. A prompt tells the user: now."],
  ["The user imagines", "Left hand, right hand, feet or tongue, for four seconds. An EEG cap records 22 channels."],
  ["Six models vote", "Each model was trained on that person's own recordings from an earlier day. Bigger dots mean more certain."],
  ["The camera checks", "The depth camera looks for gaps in the wall, and SegFormer checks for floor. A closed door is not a way to turn."],
  ["The chair goes, or waits", "At 70% certainty the command is issued. Below that the chair keeps asking. It never picks a direction by itself."],
] as const;

export function Traces({ eeg, channels, total, animate = false }: { eeg: number[][]; channels: string[]; total?: number; animate?: boolean }) {
  const n = total ?? eeg[0]?.length ?? 1;
  return (
    <svg className="traces" viewBox="0 0 600 300" role="img" aria-label={`EEG traces of ${channels.join(", ")}`}>
      {channels.map((c, k) => (
        <g key={c} transform={`translate(0 ${50 + k * 100})`}>
          <text x="0" y="5">{c}</text>
          <line x1="44" x2="600" className="axis" />
          <motion.polyline points={(eeg[k] ?? []).map((v, i) => `${(44 + (i / (n - 1)) * 556).toFixed(1)},${(-v * 36).toFixed(1)}`).join(" ")}
            initial={animate ? { clipPath: "inset(-50px 100% -50px 0)" } : false} animate={animate ? { clipPath: "inset(-50px 0% -50px 0)" } : undefined} transition={{ duration: 2.6, ease: "linear" }} />
        </g>
      ))}
    </svg>
  );
}

const route = replay.route as unknown as Route, trace = replay.trace as unknown as TraceRow[], path = trace.map((r) => [r[1], r[2]]);
const ASK = trace.findIndex((r) => r[1] > route.junctions[0].centre[0] - 8), GO = trace.findIndex((r) => r[0] >= (replay.commands.find((c) => c.command === "TURN LEFT" && c.result === "ISSUED")?.t ?? 0));
const at = (i: number, asking: boolean) => ({ x: trace[i][1], y: trace[i][2], yaw: trace[i][3], trail: path, n: i, asking });

/** The first junction of the recorded run: waiting for the answer, or (in a loop) taking the turn. */
function Corner({ go }: { go?: boolean }) {
  const t0 = useRef(0);
  const sample = useCallback(() => {
    if (!go) return at(ASK, true);
    t0.current ||= performance.now();
    return at(GO + (Math.floor((performance.now() - t0.current) / 125) % 38), false);
  }, [go]);
  return <div className="corner"><Floorplan route={route} sample={sample} follow={CENTER} span={20} label={go ? "The chair turns left" : "The chair approaches a junction"} /></div>;
}
const CENTER: [number, number] = [0.42, 0.62];

function Scene({ i }: { i: number }) {
  if (i === 0) return <div className="scene-center"><Corner /><Board id="ask" arrow={null} title="Where to?" note="Junction in 8 m" progress={0.35} /></div>;
  if (i === 1) return <><Traces eeg={trial.eeg} channels={trial.channels} animate /><p className="note">Real recording, person {trial.subject}, {trial.source}: left hand.</p></>;
  if (i === 2) return <><Votes votes={trial.votes} stagger={0.12} /><p className="note">The models&apos; real answers to that recording.</p></>;
  if (i === 3) return (
    <><img src="/media/pexels_5203511.jpg" alt="Hospital corridor with the floor and side doorways marked by the vision model" width={960} height={540} />
      <dl className="paths">{([["Left", d.paths.L], ["Straight", d.paths.S], ["Right", d.paths.R]] as const).map(([n, v]) => (
        <div key={n}><dt>{n}</dt><dd>{pct(v)}<span><motion.i initial={{ scaleX: 0 }} animate={{ scaleX: v }} /></span></dd></div>))}</dl></>
  );
  return <div className="scene-center"><Corner go /><Board id="go" arrow={d.command} title="Turn left" note={`${Math.floor(d.p * 100)}% sure, 70% needed`} progress={1} /></div>;
}

function Step({ i, onSeen }: { i: number; onSeen: (i: number) => void }) {
  const ref = useRef<HTMLLIElement>(null);
  const seen = useInView(ref, { margin: "-48% 0px -48% 0px" });
  useEffect(() => { if (seen) onSeen(i); }, [seen, i, onSeen]);
  return <li ref={ref} data-on={seen || undefined}><h3>{STEPS[i][0]}</h3><p>{STEPS[i][1]}</p><div className="step-inline"><Scene i={i} /></div></li>;
}

const FLOOR = "M8 0V180H30V400H8V620H30V820H8V1000";

/** Scroll story. The floor line on the left is drawn as you read, like the lines painted on hospital floors. */
export function Steps() {
  const [on, setOn] = useState(0);
  const ref = useRef<HTMLOListElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start 60%", "end 60%"] });
  const line = useSpring(scrollYProgress, { stiffness: 120, damping: 26 });
  const clip = useTransform(line, (v) => `inset(0 0 ${(1 - v) * 100}% 0)`);
  return (
    <section className="wrap steps">
      <div className="steps-text">
        <svg className="floorline" viewBox="0 0 40 1000" preserveAspectRatio="none" aria-hidden>
          <path d={FLOOR} className="floorline-bg" />
        </svg>
        <motion.svg className="floorline" viewBox="0 0 40 1000" preserveAspectRatio="none" aria-hidden style={{ clipPath: clip }}><path d={FLOOR} /></motion.svg>
        <ol ref={ref}>{STEPS.map((_, i) => <Step key={i} i={i} onSeen={setOn} />)}</ol>
      </div>
      <div className="steps-scene" aria-hidden>
        <AnimatePresence mode="wait">
          <motion.div key={on} initial={{ opacity: 0, y: 26 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -18 }} transition={{ duration: 0.3, ease: EASE }}><Scene i={on} /></motion.div>
        </AnimatePresence>
      </div>
    </section>
  );
}
