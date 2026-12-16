import type { Metadata } from "next";
import { TimingChart } from "@/components/charts";
import { JunctionLab } from "@/components/JunctionLab";
import { Lines } from "@/components/Motion";
import { Vision } from "@/components/Vision";
import data from "@/public/data/models.json";
import { MODEL, pct } from "@/lib/format";

export const metadata: Metadata = { title: "Technology" };

const KIND: [string, string][] = [
  ["TCFormer", "Convolutions with grouped attention"], ["ATCNet", "Attention with temporal convolutions"], ["EEGNet", "Compact convolutional network"],
  ["ShallowConvNet", "Two-layer band-power network"], ["EEGTCNet", "EEGNet with temporal convolutions"], ["CSP+LDA", "Classical spatial filters"],
];
const REAL: [string, string, string][] = [
  ["Brain signals", "Real", "Public recordings from another day than the training. Not a live headset yet."],
  ["The six models", "Real", "Trained by us, running live on every prompt."],
  ["Camera vision", "Real model", "SegFormer runs live, in the simulation on rendered pictures."],
  ["Deciding and driving", "Real code", "Our own program, running live against the simulator."],
  ["The chair and the hospital", "Simulated", "Gazebo physics. The exact position comes from the simulator."],
  ["What the user wants, and when", "Simulated", "The program picks a recording of the movement that fits the route."],
];

export default function Technology() {
  const m = data.models as Record<string, { accuracy: number }>;
  return (
    <div className="page">
      <header className="wrap page-head"><Lines as="h1" text={["Two senses,", "one decision"]} /><p>An EEG cap reads what the user wants. A camera sees what is possible. Neither moves the chair alone.</p></header>
      <section className="wrap split">
        <div><h2>Why the chair prompts</h2>
          <p>The models learned from recordings cut at the same moment around a cue. Shift that moment by half a second and most of their skill is gone. So the chair gives the cue itself and reads exactly the four seconds after it.</p></div>
        <TimingChart />
      </section>
      <section className="wrap split">
        <div><h2>Six opinions</h2><p>They make different mistakes, which is what makes a vote useful. The numbers show how often each one names the right movement out of four after a single prompt.</p></div>
        <table className="plain"><thead><tr><th scope="col">Model</th><th scope="col">Type</th><th scope="col" className="n">Correct</th></tr></thead><tbody>
          {KIND.map(([k, t]) => <tr key={k}><th scope="row">{MODEL[k]}</th><td>{t}</td><td className="n">{pct(m[k].accuracy, 1)}</td></tr>)}
          <tr data-on><th scope="row">All six together</th><td>Average of their probabilities</td><td className="n">{pct(m.all.accuracy, 1)}</td></tr></tbody></table>
      </section>
      <section className="wash"><div className="wrap"><div className="head"><Lines text={["What the camera sees"]} /><p>Green is floor the chair can use, boxes are side openings, red is something in the way. Play a clip and watch the certainties follow.</p></div><Vision /></div></section>
      <section className="wrap"><div className="head"><Lines text={["Try a junction"]} /><p>This runs the real decision code of the three-class version, where the user imagines left, right or nothing while the chair keeps rolling.</p></div><JunctionLab /></section>
      <section className="wrap split">
        <div><h2>What is real, what is simulated</h2><p>The next steps are a live headset and a real chair.</p></div>
        <table className="plain"><tbody>{REAL.map(([a, b, c]) => <tr key={a}><th scope="row">{a}</th><td className="kind" data-sim={b === "Simulated" || undefined}>{b}</td><td>{c}</td></tr>)}</tbody></table>
      </section>
    </div>
  );
}
