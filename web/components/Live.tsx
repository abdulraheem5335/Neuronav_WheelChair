"use client";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { pct, sure } from "@/lib/format";
import type { Command, LogLine, Pose, Route, Run, Votes as V } from "@/lib/types";
import { Arrow, Board } from "./Board";
import { Floorplan, type Sample } from "./Floorplan";
import { Traces } from "./Steps";
import { usePlayback } from "./usePlayback";
import { Votes } from "./Votes";

type Status = {
  state: string; subject: string; model: string; vision_src: string; t: number; done: boolean; signal_lost: string[]; junction: number; junctions?: number;
  dist?: number | null; v?: number; prompt?: number | null; pose?: number[] | null; vision?: Record<string, number>; p_eeg?: number[];
};
type Eeg = { prompt: number | null; progress: number; imagines: string | null; source: string | null; channels: string[]; samples: number; eeg: number[][]; last: { id: number; votes: V; ms: number } | null };
type Data = { running: false } | { running: true; status: Status; eeg: Eeg | null; route: Route | null; log: LogLine[] };
type Item = { id: string; subject: string; model: string; time: number; junction_acc: number; junctions: number };

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
const START = `cd mvp/gazebo
source /opt/ros/lyrical/setup.bash && source install/setup.bash
ros2 launch neuronav_wheelchair wheelchair.launch.py`;

export function Live() {
  const [d, setD] = useState<Data | null>(null);
  useEffect(() => {
    let stop = false, id: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try { const x = await (await fetch("/api/live")).json(); if (!stop) setD(x); } catch { if (!stop) setD({ running: false }); }
      if (!stop) id = setTimeout(poll, document.hidden ? 2000 : 300);
    };
    poll();
    return () => { stop = true; clearTimeout(id); };
  }, []);
  if (!d) return <div className="wrap console-wait" />;
  return d.running ? <Console d={d} /> : <Idle />;
}

function Console({ d }: { d: Extract<Data, { running: true }> }) {
  const { status: s, eeg, route, log } = d;
  const pose = useRef<Pose | null>(null), trail = useRef<number[][]>([]), asking = useRef(false), seed = useRef("");
  useEffect(() => {
    const key = JSON.stringify(route?.junctions.map((j) => j.centre));
    if (seed.current !== key) { seed.current = key; trail.current = route ? [route.start, ...route.junctions.slice(0, Math.max(0, s.junction)).map((j) => j.centre)] : []; }
    asking.current = !!s.prompt;
    if (s.pose) {
      const [x, y, yaw] = s.pose, l = trail.current.at(-1);
      pose.current = { x, y, yaw };
      if (!l || Math.hypot(l[0] - x, l[1] - y) > 0.15) trail.current.push([x, y]);
    }
  }, [s, route]);
  const sample = useCallback((): Sample | null => pose.current && { ...pose.current, trail: trail.current, n: trail.current.length, asking: asking.current }, []);
  const last = log.findLast((l): l is Command => l.kind === "command" && l.result === "ISSUED");
  const lost = s.signal_lost.length > 0;
  return (
    <div className="wrap console">
      <div className="console-top">
        <Board id={s.state + (last?.t ?? 0)} arrow={lost ? "STOP" : last?.command ?? null} title={cap(s.state)} progress={eeg?.prompt ? eeg.progress : 0}
          note={last ? `Last command: ${last.command!.toLowerCase()}, ${sure(last)} sure` : "No command yet"} />
        <dl className="facts">
          <div><dt>Speed</dt><dd>{(s.v ?? 0).toFixed(2)} <small>m/s</small></dd></div>
          <div><dt>Junction</dt><dd>{Math.min(s.junction + 1, s.junctions ?? 99)} <small>of {s.junctions ?? "?"}</small></dd></div>
          <div><dt>Ahead</dt><dd>{s.dist == null ? "0" : Math.max(0, s.dist).toFixed(1)} <small>m</small></dd></div>
          <div><dt>Time</dt><dd>{Math.round(s.t)} <small>s</small></dd></div>
        </dl>
      </div>
      <div className="console-grid">
        <section className="p-cam"><h2>Camera</h2>
          {s.vision_src === "segformer" ? <><Camera /><dl className="paths">{(["L", "S", "R"] as const).map((b) => { const v = s.vision?.[b] ?? 0; return <div key={b}><dt>{{ L: "Left", S: "Straight", R: "Right" }[b]}</dt><dd>{pct(v)}<span><motion.i animate={{ scaleX: v }} transition={{ duration: 0.3 }} /></span></dd></div>; })}</dl></>
            : <p className="note">This run uses scripted camera values (vision:=script).</p>}</section>
        <section className="p-eeg"><h2>Brain signal <small>{lost && s.signal_lost.includes("EEG") ? "no signal" : s.model === "mvp" ? "listening" : eeg?.prompt ? `prompt ${eeg.prompt}: the user imagines ${eeg.imagines === "rest" ? "nothing" : eeg.imagines}` : "no prompt, not listening"}</small></h2>
          {eeg ? <Traces eeg={eeg.eeg} channels={eeg.channels} total={eeg.samples} /> : s.model === "mvp" ? <EegPicture /> : <p className="note">The models are loading.</p>}</section>
        {s.model !== "mvp" && <section className="p-votes"><h2>Votes <small>{eeg?.last ? `prompt ${eeg.last.id}, ${eeg.last.ms} ms` : "after the first prompt"}</small></h2><Votes votes={eeg?.last?.votes} /></section>}
      </div>
      <div className="console-low">
        <section className="p-map"><h2>Floor plan</h2>{route && <Floorplan route={route} sample={sample} label="Where the chair is now" />}</section>
        <Log log={log} />
      </div>
    </div>
  );
}

function Picture({ name, alt, every, className }: { name: string; alt: string; every: number; className?: string }) {
  const [src, setSrc] = useState("");
  useEffect(() => {
    let stop = false, id: ReturnType<typeof setTimeout>;
    const next = () => {
      const url = `/api/live/image?name=${name}&t=${Date.now()}`, im = new Image();
      im.onload = im.onerror = (e) => { if (stop) return; if (typeof e !== "string" && e.type === "load") setSrc(url); id = setTimeout(next, every); };
      im.src = url;
    };
    next();
    return () => { stop = true; clearTimeout(id); };
  }, [name, every]);
  return src ? <img src={src} alt={alt} className={className} /> : <p className="note">Loading the picture.</p>;
}
const Camera = () => <div className="camera"><Picture name="camera" every={350} alt="The chair's camera with floor, openings and obstacles marked by SegFormer" /></div>;
const EegPicture = () => <Picture name="eeg" every={400} alt="EEG and decoder output" />;

export function Log({ log }: { log: LogLine[] }) {
  const [only, setOnly] = useState(false);
  const c = log.filter((l): l is Command => l.kind === "command"), issued = c.filter((l) => l.result === "ISSUED");
  const ok = issued.filter((l) => l.imagined === l.wanted).length;
  const rows = useMemo(() => log.map((l, i) => ({ l, i })).filter(({ l }) => !only || (l.kind === "command" && l.result === "ISSUED")).reverse(), [log, only]);
  return (
    <section className="log">
      <div className="log-head"><h2>Command log</h2><p>{issued.length} issued, {ok} of them what the user wanted. {c.length - issued.length} withheld.</p>
        <label className="switch"><input type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} /><i />Issued only</label></div>
      <div className="scroll log-body"><table>
        <thead><tr><th scope="col" className="n">Time</th><th scope="col">Result</th><th scope="col">Command</th><th scope="col" className="n">Certainty</th><th scope="col">User imagined</th><th scope="col">Models agree</th><th scope="col">Why</th><th scope="col" className="n">To junction</th></tr></thead>
        <tbody><AnimatePresence initial={false}>{rows.map(({ l, i }) => (
          <motion.tr key={i} layout="position" initial={{ opacity: 0, backgroundColor: "#ffc81f" }} animate={{ opacity: 1, backgroundColor: "#ffc81f00" }} transition={{ duration: 0.9 }} data-kind={l.kind === "event" ? "event" : l.result}>
            <td className="n">{l.t.toFixed(1)} s</td>
            {l.kind === "event" ? <><td>Event</td><td colSpan={6}>{cap(l.text)}</td></> : <>
              <td><span className="state">{l.result === "ISSUED" ? "Issued" : "Withheld"}</span></td>
              <td className="cmd">{l.command ? <><Arrow kind={l.command} size={18} />{cap(l.command.toLowerCase())}</> : ""}</td>
              <td className="n">{sure(l)}</td>
              <td data-miss={l.result === "ISSUED" && l.imagined !== l.wanted ? "" : undefined}>{cap(l.wanted)}</td><td>{agree(l.votes)}</td><td className="why">{cap(l.reason)}</td><td className="n">{l.dist.toFixed(1)} m</td></>}
          </motion.tr>))}</AnimatePresence></tbody>
      </table>{!rows.length && <p className="note">Nothing yet.</p>}</div>
    </section>
  );
}

function agree(v: V | null) {
  if (!v) return "";
  const n = [0, 0, 0, 0];
  Object.values(v).forEach((p) => n[p.indexOf(Math.max(...p))]++);
  const k = n.indexOf(Math.max(...n));
  return `${n[k]}/${Object.keys(v).length} ${["left hand", "right hand", "feet", "tongue"][k]}`;
}

function Idle() {
  const [runs, setRuns] = useState<Item[] | null>(null), [id, setId] = useState(""), [run, setRun] = useState<Run | null>(null), [copied, setCopied] = useState(false);
  useEffect(() => { fetch("/api/runs").then((r) => r.json()).then((r: Item[]) => { setRuns(r); if (r[0]) setId(r[0].id); }).catch(() => setRuns([])); }, []);
  useEffect(() => { if (id) { setRun(null); fetch(`/api/runs?id=${encodeURIComponent(id)}`).then((r) => r.json()).then(setRun).catch(() => {}); } }, [id]);
  return (
    <div className="wrap idle">
      <div className="idle-start">
        <div><h2>No simulation is running</h2><p>Start it in a terminal. This page picks it up by itself.</p></div>
        <div className="code"><pre>{START}</pre><button onClick={() => navigator.clipboard.writeText(START).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1800); })}>{copied ? "Copied" : "Copy"}</button></div>
      </div>
      <div className="idle-runs">
        <div className="log-head"><h2>Finished runs</h2>
          {!!runs?.length && <select value={id} onChange={(e) => setId(e.target.value)} aria-label="Run">{runs.map((r) => <option key={r.id} value={r.id}>{stamp(r.id)}, person {r.subject}, {r.model === "all" ? "all six models" : r.model}, {Math.round(r.junction_acc * r.junctions)} of {r.junctions} junctions right</option>)}</select>}</div>
        {runs && !runs.length && <p className="note">Runs appear here after the chair reaches its goal.</p>}
        {run?.route && <Replay key={id} run={run} />}
        {run && !run.route && <><p className="note">This older run has no floor plan. Its command log is complete.</p><Log log={run.commands} /></>}
      </div>
    </div>
  );
}
const stamp = (id: string) => id.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d).*/, "$3.$2.$1 $4:$5");

function Replay({ run }: { run: Run }) {
  const [playing, setPlaying] = useState(true), [speed, setSpeed] = useState(4);
  const { t, end, done, prompt, progress, sample, seek } = usePlayback(run.trace, run.commands, speed, playing);
  const shown = useMemo(() => run.commands.slice(0, done + 1), [run, done]);
  const last = shown.findLast((l): l is Command => l.kind === "command" && l.result === "ISSUED");
  const lastVotes = shown.findLast((l): l is Command => l.kind === "command" && !!l.votes);
  return (
    <>
      <div className="player">
        <div className="p-map"><Floorplan route={run.route} sample={sample} label="Replay of the run" /></div>
        <div className="player-side">
          <Board id={prompt ? `p${prompt.prompt}` : `c${last?.t ?? "s"}`} arrow={prompt ? null : last?.command ?? null} title={prompt ? "Where to?" : last ? cap(last.command!.toLowerCase()) : "Parked"} note={prompt ? `The user imagines: ${prompt.wanted}` : last ? `${sure(last)} sure` : "Waiting for go"} progress={progress} />
          <Votes votes={lastVotes?.votes} />
          <div className="transport"><button className="button" onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
            <input type="range" min={0} max={end} step={0.5} value={t} onChange={(e) => seek(Number(e.target.value))} aria-label="Time in the run" />
            <button className="link" onClick={() => setSpeed(speed === 8 ? 1 : speed * 2)} aria-label="Playback speed">{speed}x</button></div>
        </div>
      </div>
      <Log log={shown} />
    </>
  );
}
