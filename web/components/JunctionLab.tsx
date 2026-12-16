"use client";
import { motion } from "motion/react";
import { useState } from "react";
import bench from "@/public/data/benchmark.json";
import { METHOD, pct } from "@/lib/format";
import type { Branch } from "@/lib/types";
import { Arrow } from "./Board";

type Out = { method: string; choice: string; correct: boolean; time: number; stops: number; wait: number; trace: number[][] };
const NAME = { L: "Left", S: "Straight", R: "Right" } as const, SIGN = { L: "TURN LEFT", S: "GO", R: "TURN RIGHT" } as const;
const ALL: Branch[] = ["L", "S", "R"];

/** One approach to a junction, computed by the MVP's Python code on request. */
export function JunctionLab() {
  const [user, setUser] = useState("A03"), [target, setTarget] = useState<Branch>("L"), [seed, setSeed] = useState(0);
  const [vision, setVision] = useState<Record<Branch, number>>({ L: 0.8, S: 0.8, R: 0.8 });
  const [open, setOpen] = useState<Branch[]>(ALL);
  const [out, setOut] = useState<Out[] | null>(null), [err, setErr] = useState(""), [busy, setBusy] = useState(false), [n, setN] = useState(0);
  const drive = async () => {
    setBusy(true); setErr("");
    try {
      const r = await fetch("/api/junction", { method: "POST", body: JSON.stringify({ user, target, seed, branches: open, vision }) });
      const d = await r.json();
      if (r.ok) { setOut(d); setN(n + 1); } else setErr(d.error);
    } catch { setErr("The website's server did not answer. Is it still running?"); }
    setBusy(false);
  };
  const tmax = out ? Math.max(...out.map((o) => o.time)) : 1;
  return (
    <div className="lab">
      <form onSubmit={(e) => { e.preventDefault(); drive(); }}>
        <label>Whose brain recordings
          <select value={user} onChange={(e) => setUser(e.target.value)}>{bench.bnci.per_user.map((p) => <option key={p.user} value={p.user}>Person {p.user}, read correctly {pct(p.decoder)}</option>)}</select></label>
        <fieldset><legend>Ways at the junction, and how well the camera sees them</legend>
          {ALL.map((b) => <div className="way" key={b}>
            <label><input type="checkbox" checked={open.includes(b)} onChange={() => { const o = open.includes(b) ? open.filter((x) => x !== b) : ALL.filter((x) => x === b || open.includes(x)); if (o.length) { setOpen(o); if (!o.includes(target)) setTarget(o[0]); } }} />{NAME[b]}</label>
            <input type="range" min={0.15} max={1} step={0.05} value={vision[b]} disabled={!open.includes(b)} aria-label={`Camera certainty ${NAME[b]}`} onChange={(e) => setVision({ ...vision, [b]: Number(e.target.value) })} /><output>{pct(vision[b])}</output></div>)}
        </fieldset>
        <fieldset className="targets"><legend>Where the user wants to go</legend>
          {ALL.map((b) => <button type="button" key={b} disabled={!open.includes(b)} aria-pressed={target === b} onClick={() => setTarget(b)}><Arrow kind={SIGN[b]} size={28} />{NAME[b]}</button>)}</fieldset>
        <div className="actions"><button className="button" disabled={busy}>{busy ? "Driving" : "Drive"}</button>
          <button type="button" className="link" onClick={() => setSeed((seed + 1) % 1000)}>Use other recordings (set {seed + 1})</button></div>
        {err && <p role="alert" className="error">{err}</p>}
      </form>
      <div className="lab-out">
        {!out && <p className="note">Press Drive. Three ways of deciding then approach the same junction with the same brain recordings, starting 15 m away.</p>}
        {out?.map((o) => (
          <div key={o.method} className="lane" data-on={o.method === "ours" || undefined}>
            <p><b>{METHOD[o.method]}</b><span data-ok={o.correct}>{o.correct ? "Right way" : "Wrong way"}: {NAME[o.choice as Branch]?.toLowerCase() ?? o.choice}</span><em>{o.time.toFixed(1)} s{o.stops ? `, stopped ${o.wait.toFixed(1)} s` : ", no stop"}</em></p>
            <Lane o={o} key={n} tmax={tmax} />
          </div>
        ))}
        {out && <p className="note">Colour strength shows speed. All three lanes play at four times real speed.</p>}
      </div>
    </div>
  );
}

function Lane({ o, tmax }: { o: Out; tmax: number }) {
  const pos = o.trace.map((t) => Math.min(100, Math.max(0, (1 - t[1] / 15) * 100)));
  const times = o.trace.map((t) => t[0] / o.trace.at(-1)![0]);
  return (
    <div className="track" title={`${o.time.toFixed(1)} of ${tmax.toFixed(1)} s`}>
      {o.trace.slice(1).map((t, i) => <i key={i} style={{ left: `${pos[i]}%`, width: `${Math.max(0, pos[i + 1] - pos[i]) + 0.15}%`, opacity: 0.12 + 0.88 * t[2] }} />)}
      <motion.b initial={{ left: "0%" }} animate={{ left: pos.map((p) => `${p}%`) }} transition={{ duration: o.trace.at(-1)![0] / 4, times, ease: "linear" }} />
    </div>
  );
}
