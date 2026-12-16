import type { Metadata } from "next";
import { Adaptation, Methods, People, ThresholdExplorer } from "@/components/charts";
import { Lines } from "@/components/Motion";
import bench from "@/public/data/benchmark.json";
import comparison from "@/public/data/comparison.json";

export const metadata: Metadata = { title: "Results" };
const acc = (model: string, adapt: string) => Math.round(1000 * comparison.find((c) => c.model === model && c.adapt === adapt)!.junction_acc) / 10;
const hard = (p: { decoder: number }[]) => p.filter((u) => u.decoder < 0.7).length;

export default function Results() {
  return (
    <div className="page">
      <header className="wrap page-head"><Lines as="h1" text={["Results"]} /><p>All numbers come from recordings the models never saw in training. The driving itself is simulated.</p></header>
      <section className="wrap split">
        <div><h2>Six models decide better than one</h2>
          <p>Drag the slider. A low bar gives fast answers and some wrong ones. A high bar is safe but slow. We use 70%.</p>
          <p>&ldquo;Command while resting&rdquo; is how often a prompt led to a command although the user imagined nothing.</p></div>
        <ThresholdExplorer />
      </section>
      <section className="wrap split">
        <div><h2>Deciding on the way saves time</h2>
          <p>Stopping at every junction to think is careful but slow. NeuroNav starts listening as soon as it sees the junction and slows down only as much as its doubt requires.</p>
          <p className="note">Three-class version. Routes of 84 to 128 m with six junctions; camera values drawn at random.</p></div>
        <Methods />
      </section>
      <section className="wrap split">
        <div><h2>Some people are harder to read</h2>
          <p>Left and right hand were read correctly less than 70% of the time in {hard(bench.bnci.per_user)} of {bench.bnci.users} people with their own decoder, and in {hard(bench.mmidb.per_user)} of {bench.mmidb.users} with a decoder trained on others. All of them are in the results.</p></div>
        <People />
      </section>
      <section className="wrap split">
        <div><h2>Brains change overnight</h2>
          <p>A decoder trained on one day drifts on the next. Letting a stronger model adapt to today&apos;s signal raised junction accuracy from {acc("EEGNet", "fixed")}% to {acc("TCFormer", "live EA+BN")}%.</p>
          <p className="note">Tested offline, nine people, three training runs each. Not connected to the simulated chair yet.</p></div>
        <Adaptation />
      </section>
    </div>
  );
}
