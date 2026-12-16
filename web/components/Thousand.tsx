"use client";
import { useInView } from "motion/react";
import { useRef } from "react";
import data from "@/public/data/models.json";
import { Lines } from "./Motion";

const r = data.models.all.theta["0.7"];
const right = Math.round(r.correct * 1000), wrong = Math.round(r.wrong * 1000);

/** 1000 decisions as dots: the measured rates, drawn one by one. */
export function Thousand() {
  const ref = useRef<SVGSVGElement>(null);
  const on = useInView(ref, { once: true, amount: 0.35 });
  return (
    <section className="wrap thousand">
      <div>
        <Lines text={["In a thousand", `decisions, ${wrong} wrong`]} />
        <ul className="legend big">
          <li><i className="k-right" />{right} gave the command the user wanted</li>
          <li><i className="k-none" />{1000 - right - wrong} gave no command, so the chair waited</li>
          <li><i className="k-wrong" />{wrong} gave a wrong command</li>
        </ul>
        <p className="note">Rates from simulated decisions with the recordings of nine people, on data the models had not seen. Camera values were drawn at random. A decision took {r.prompts.toFixed(1)} prompts on average, about 12 seconds.</p>
      </div>
      <svg ref={ref} viewBox="0 0 400 250" role="img" aria-label={`${right} right, ${1000 - right - wrong} without a command, ${wrong} wrong`} className={on ? "dots on" : "dots"}>
        {Array.from({ length: 1000 }, (_, i) => {
          const c = Math.floor(i / 25), y = i % 25;
          return <circle key={i} cx={5 + c * 10} cy={5 + y * 10} r="3.600" className={i < right ? "k-right" : i < 1000 - wrong ? "k-none" : "k-wrong"}
            style={{ transitionDelay: `${c * 22 + y * 5}ms` }} />;
        })}
      </svg>
    </section>
  );
}
