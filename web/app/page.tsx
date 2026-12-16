import Link from "next/link";
import { Hero } from "@/components/Hero";
import { Lines } from "@/components/Motion";
import { Signs } from "@/components/Signs";
import { Steps } from "@/components/Steps";
import { Thousand } from "@/components/Thousand";
import { Video } from "@/components/Video";
import demo from "@/public/data/demo.json";

export default function Home() {
  return (
    <>
      <Hero />
      <div className="wrap intro">
        <Lines text={["A wrong turn is worse", "than a short wait"]} />
        <p>Reading intentions from an EEG cap is never perfect. NeuroNav is built around that: several models instead of one, a camera as second opinion, and a chair that waits when it is in doubt.</p>
      </div>
      <Steps />
      <Signs />
      <Thousand />
      <section className="wrap filmed">
        <div className="head">
          <Lines text={["Tried on real", "corridor video"]} />
          <p>An earlier version with three classes: left, right and rest. Video, vision and EEG are real, the chair&apos;s motion is simulated. Over {demo.scenes} such scenes with {demo.users} people it chose correctly in {Math.round(demo.correct * 100)}%.</p>
        </div>
        <Video src="/media/demo.mp4" poster="/media/demo.jpg" label="NeuroNav choosing paths in hospital corridor video" />
      </section>
      <section className="next">
        <div className="wrap">
          <Lines text={["See it drive"]} />
          <p>Start the simulation and watch every prompt, vote and command as it happens.</p>
          <Link className="button dark" href="/live">Open the live run</Link>
        </div>
      </section>
    </>
  );
}
