"use client";
import { motion } from "motion/react";
import { useMemo, useState } from "react";
import bench from "@/public/data/benchmark.json";
import comparison from "@/public/data/comparison.json";
import data from "@/public/data/models.json";
import { METHOD, MODEL, pct } from "@/lib/format";

const MODELS = ["CSP+LDA", "EEGNet", "ShallowConvNet", "EEGTCNet", "ATCNet", "TCFormer"] as const;
type Name = (typeof MODELS)[number] | "all";
type Theta = keyof typeof data.models.all.theta;

function Pick<T extends string>({ value, options, onChange, label }: { value: T; options: readonly (readonly [T, string])[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="pick" role="group" aria-label={label}>
      {options.map(([k, name]) => (
        <button key={k} aria-pressed={value === k} onClick={() => onChange(k)}>
          {value === k && <motion.i layoutId={`pick-${label}`} transition={{ duration: 0.3 }} />}<span>{name}</span>
        </button>
      ))}
    </div>
  );
}

/** Accuracy against where the 4.5 s window ends: why the chair has to prompt. */
export function TimingChart() {
  const [on, setOn] = useState<Name>("TCFormer");
  const [at, setAt] = useState<number | null>(null);
  const k0 = data.window_end.indexOf(1), ends = data.window_end.slice(k0);
  const W = 760, H = 380, L = 46, R = 96, T = 14, B = 44;
  const x = (i: number) => L + (i / (ends.length - 1)) * (W - L - R), y = (v: number) => T + (1 - v) * (H - T - B);
  const val = (m: Name) => (data.timing as Record<string, number[]>)[m].slice(k0);
  const line = (m: Name) => val(m).map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  return (
    <figure className="chart">
      <figcaption>Correct out of four movements, by where the reading window ends</figcaption>
      <Pick label="Model" value={on} onChange={setOn} options={MODELS.map((m) => [m as Name, MODEL[m]] as const)} />
      <div className="plot" onPointerLeave={() => setAt(null)} onPointerMove={(e) => {
        const b = e.currentTarget.getBoundingClientRect();
        setAt(Math.max(0, Math.min(ends.length - 1, Math.round((((e.clientX - b.left) / b.width) * W - L) / (W - L - R) * (ends.length - 1)))));
      }}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Accuracy rises sharply only when the window ends four seconds after the prompt">
          {[0, 0.25, 0.5, 0.75, 1].map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" /><text x={L - 8} y={y(v) + 4} textAnchor="end">{pct(v)}</text></g>)}
          {ends.map((e, i) => Number.isInteger(e) && <text key={e} x={x(i)} y={H - B + 22} textAnchor="middle">{e} s</text>)}
          <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle">after the prompt</text>
          <line x1={L} x2={W - R} y1={y(0.25)} y2={y(0.25)} className="ref" /><text x={W - R + 8} y={y(0.25) + 4}>guessing</text>
          {MODELS.filter((m) => m !== on).map((m) => <path key={m} d={line(m)} className="ctx" />)}
          <motion.path key={on} d={line(on)} className="main" initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.1, ease: "easeInOut" }} />
          <circle cx={x(ends.length - 1)} cy={y(val(on).at(-1)!)} r="5" className="dot" />
          <text x={W - R + 12} y={y(val(on).at(-1)!) + 5} className="strong">{pct(val(on).at(-1)!)}</text>
          {at !== null && <><line x1={x(at)} x2={x(at)} y1={T} y2={H - B} className="cross" /><circle cx={x(at)} cy={y(val(on)[at])} r="5" className="dot" /></>}
        </svg>
        {at !== null && <div className="tip" style={{ left: `${(x(at) / W) * 100}%`, transform: `translateX(${at > ends.length / 2 ? "calc(-100% - 12px)" : "12px"})` }}>
          <b>{ends[at].toFixed(2)} s</b>{MODELS.map((m) => <span key={m} data-on={m === on || undefined}>{MODEL[m]}<em>{pct(val(m)[at])}</em></span>)}</div>}
      </div>
    </figure>
  );
}

/** What happens to commands when the certainty needed goes up or down. */
export function ThresholdExplorer() {
  const [k, setK] = useState(data.thetas.indexOf("0.7"));
  const th = data.thetas[k] as Theta;
  const rows: Name[] = ["all", "TCFormer", "ATCNet", "EEGNet", "ShallowConvNet", "EEGTCNet", "CSP+LDA"];
  return (
    <figure className="chart">
      <figcaption>What becomes of a decision</figcaption>
      <div className="slider">
        <label htmlFor="theta">Certainty needed <b>{pct(Number(th))}</b></label>
        <input id="theta" type="range" min={0} max={data.thetas.length - 1} value={k} onChange={(e) => setK(Number(e.target.value))} aria-valuetext={pct(Number(th))} />
      </div>
      <ul className="legend"><li><i className="k-right" />Right command</li><li><i className="k-none" />No command in 8 prompts</li><li><i className="k-wrong" />Wrong command</li></ul>
      <div className="scroll"><table className="bars">
        <thead><tr><th scope="col">Model</th><th scope="col"><span className="sr">Outcome</span></th><th scope="col" className="n">Wrong</th><th scope="col" className="n">Prompts</th><th scope="col" className="n">Command while resting</th></tr></thead>
        <tbody>{rows.map((m) => {
          const t = data.models[m].theta[th];
          return (
            <tr key={m} data-on={m === "all" || undefined}>
              <th scope="row">{MODEL[m]}</th>
              <td className="wide"><span className="stack" title={`${pct(t.correct, 1)} right, ${pct(t.undecided, 1)} no command, ${pct(t.wrong, 1)} wrong`}>
                {([["right", t.correct], ["none", t.undecided], ["wrong", t.wrong]] as const).map(([c, v]) => v > 0.002 && <motion.i key={c} className={`k-${c}`} initial={false} animate={{ flexGrow: v }} transition={{ duration: 0.5 }}>{v > 0.2 ? pct(v) : ""}</motion.i>)}
              </span></td>
              <td className="n">{pct(t.wrong, 1)}</td><td className="n">{t.prompts.toFixed(1)}</td><td className="n">{pct(t.false_at_rest, 1)}</td>
            </tr>
          );
        })}</tbody>
      </table></div>
    </figure>
  );
}

const SETS = [["bnci", "9 people, own decoder"], ["mmidb", "105 people, a decoder trained on others"]] as const;

export function Methods() {
  const [set, setSet] = useState<"bnci" | "mmidb">("bnci");
  const s = ["ours", "stop_decide", "vanacker", "direct"].map((m) => bench[set].summary.find((r) => r.method === m)!);
  const max = 180;
  return (
    <figure className="chart">
      <figcaption>Same routes, same brain recordings, four ways of deciding</figcaption>
      <Pick label="Dataset" value={set} onChange={setSet} options={SETS.map(([k, n]) => [k, k === "mmidb" ? n.replace("105", String(bench.mmidb.users)) : n] as const)} />
      <div className="scroll"><table className="bars">
        <thead><tr><th scope="col">Method</th><th scope="col">Junctions right</th><th scope="col">Time for the route</th><th scope="col" className="n">Full stops</th></tr></thead>
        <tbody>{s.map((r) => (
          <tr key={r.method} data-on={r.method === "ours" || undefined}>
            <th scope="row">{METHOD[r.method]}</th>
            <td className="wide"><Bar v={r.junction_acc} label={pct(r.junction_acc)} on={r.method === "ours"} /></td>
            <td className="wide"><Bar v={r.time_s / max} label={`${Math.round(r.time_s)} s`} on={r.method === "ours"} /></td>
            <td className="n">{r.stops.toFixed(1)}</td>
          </tr>))}</tbody>
      </table></div>
    </figure>
  );
}

function Bar({ v, label, on }: { v: number; label: string; on?: boolean }) {
  return <span className="bar"><motion.i data-on={on || undefined} initial={{ width: 0 }} whileInView={{ width: `${v * 82}%` }} animate={{ width: `${v * 82}%` }} viewport={{ once: true }} /><em>{label}</em></span>;
}

/** Every person: how well the decoder reads them against how often the chair takes the right way. */
export function People() {
  const [m, setM] = useState<"ours" | "stop_decide" | "vanacker">("ours");
  const [hit, setHit] = useState<number | null>(null);
  const pts = useMemo(() => [...bench.mmidb.per_user.map((p) => ({ ...p, own: false })), ...bench.bnci.per_user.map((p) => ({ ...p, own: true }))], []);
  const W = 760, H = 430, L = 72, R = 20, T = 14, B = 46;
  const x = (v: number) => L + ((v - 0.3) / 0.7) * (W - L - R), y = (v: number) => T + (1 - (v - 0.3) / 0.7) * (H - T - B);
  const h = hit === null ? null : pts[hit];
  return (
    <figure className="chart">
      <figcaption>One dot per person</figcaption>
      <Pick label="Way of deciding" value={m} onChange={setM} options={[["ours", METHOD.ours], ["stop_decide", METHOD.stop_decide], ["vanacker", METHOD.vanacker]]} />
      <ul className="legend"><li><i className="k-right" />Decoder trained on this person</li><li><i className="k-none" />Decoder trained on other people</li></ul>
      <div className="plot" onPointerLeave={() => setHit(null)} onPointerMove={(e) => {
        const b = e.currentTarget.getBoundingClientRect(), px = ((e.clientX - b.left) / b.width) * W, py = ((e.clientY - b.top) / b.height) * H;
        let best = -1, dist = 26 ** 2;
        pts.forEach((p, i) => { const q = (x(p.decoder) - px) ** 2 + (y(p[m]) - py) ** 2; if (q < dist) { dist = q; best = i; } });
        setHit(best < 0 ? null : best);
      }}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="People whose brain signals are read better also reach more junctions correctly">
          {[0.4, 0.6, 0.8, 1].map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" /><text x={L - 8} y={y(v) + 4} textAnchor="end">{pct(v)}</text><text x={x(v)} y={H - B + 20} textAnchor="middle">{pct(v)}</text></g>)}
          <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle">Left or right hand read correctly</text>
          <text transform={`translate(14 ${(T + H - B) / 2}) rotate(-90)`} textAnchor="middle">Junctions right</text>
          {pts.map((p, i) => <motion.circle key={p.user} cx={x(p.decoder)} initial={false} animate={{ cy: y(p[m]) }} transition={{ duration: 0.6 }} r={hit === i ? 8 : 5.5} className={p.own ? "pt own" : "pt"} />)}
        </svg>
        {h && <div className="tip" style={{ left: `${(x(h.decoder) / W) * 100}%`, top: `${(y(h[m]) / H) * 100}%`, transform: `translate(${h.decoder > 0.65 ? "calc(-100% - 14px)" : "14px"}, -50%)` }}><b>{h.user}</b><span>Hand read correctly<em>{pct(h.decoder)}</em></span><span>Junctions right<em>{pct(h[m])}</em></span></div>}
      </div>
    </figure>
  );
}

export function Adaptation() {
  const name: Record<string, string> = { fixed: "as trained", "live EA": "adapting to today's signal", "live EA+BN": "adapting, with updated normalisation" };
  return (
    <figure className="chart">
      <figcaption>Junctions right, three-class decoder that listens all the time</figcaption>
      <table className="bars"><tbody>{comparison.map((r) => {
        const best = r.model === "TCFormer" && r.adapt === "live EA+BN";
        return <tr key={r.model + r.adapt} data-on={best || undefined}><th scope="row">{r.model}<small>{name[r.adapt]}</small></th><td className="wide"><Bar v={r.junction_acc} label={pct(r.junction_acc, 1)} on={best} /></td></tr>;
      })}</tbody></table>
    </figure>
  );
}
