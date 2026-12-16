"use client";
import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef } from "react";
import type { Pose, Route } from "@/lib/types";

export type Sample = Pose & { trail: ArrayLike<number[]>; n: number; asking: boolean };
const STEP = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const TURN = { S: 0, L: 1, R: 3 } as const;

/** Hospital floor seen from above, in metres (y up). Drawn from the simulator's own route file. */
function useFloor(route: Route) {
  return useMemo(() => {
    const p = ([x, y]: number[]) => `${x.toFixed(2)} ${(-y).toFixed(2)}`;
    const main = [route.start, ...route.junctions.map((j) => j.centre), route.finish];
    const stubs = route.junctions.flatMap((j) => j.branches.filter((b) => b !== j.target).map((b) => {
      const [dx, dy] = STEP[(j.heading + TURN[b]) % 4];
      return [j.centre, [j.centre[0] + dx * 2 * route.cell, j.centre[1] + dy * 2 * route.cell]];
    }));
    const d = [`M${main.map(p).join("L")}`, ...stubs.map((s) => `M${s.map(p).join("L")}`)].join("");
    const all = [...main, ...stubs.map((s) => s[1])];
    const xs = all.map((a) => a[0]), ys = all.map((a) => -a[1]);
    const pad = 2.6;
    return { d, box: [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) - Math.min(...xs) + 2 * pad, Math.max(...ys) - Math.min(...ys) + 2 * pad] };
  }, [route]);
}

/**
 * sample() is called every frame and returns where the chair is now; the plan eases towards it.
 * follow: keep the chair at this point of the picture (0..1) with `span` metres visible; otherwise the whole route is shown.
 */
export function Floorplan({ route, sample, follow, span = 24, label }: { route: Route; sample: () => Sample | null; follow?: [number, number]; span?: number; label: string }) {
  const { d, box } = useFloor(route);
  const svg = useRef<SVGSVGElement>(null), world = useRef<SVGGElement>(null), chair = useRef<SVGGElement>(null);
  const trail = useRef<SVGPolylineElement>(null), ask = useRef<SVGGElement>(null);
  const still = useReducedMotion();
  const get = useRef(sample);
  useEffect(() => { get.current = sample; });

  useEffect(() => {
    let raf = 0, last = performance.now(), n = -1;
    const now = { x: NaN, y: 0, yaw: 0, cx: 0, cy: 0 };
    const frame = (t: number) => {
      const dt = Math.min(0.1, (t - last) / 1000);
      last = t;
      const s = get.current();
      if (s && svg.current) {
        const k = 1 - Math.exp(-dt * 10), kc = 1 - Math.exp(-dt * 2.2);
        const jump = Number.isNaN(now.x) || Math.hypot(s.x - now.x, s.y - now.y) > 6;
        if (jump) Object.assign(now, { x: s.x, y: s.y, yaw: s.yaw, cx: s.x, cy: s.y });
        now.x += (s.x - now.x) * k; now.y += (s.y - now.y) * k;
        now.yaw += (((s.yaw - now.yaw + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI) * k;
        now.cx += (now.x - now.cx) * kc; now.cy += (now.y - now.cy) * kc;
        chair.current?.setAttribute("transform", `translate(${now.x} ${-now.y}) rotate(${(-now.yaw * 180) / Math.PI})`);
        if (ask.current) ask.current.style.opacity = s.asking ? "1" : "0";
        if (follow) {
          const w = svg.current.clientWidth, h = svg.current.clientHeight;
          const vh = (span * h) / Math.max(w, 1);
          svg.current.setAttribute("viewBox", `0 0 ${span} ${vh}`);
          world.current?.setAttribute("transform", `translate(${span * follow[0] - now.cx} ${vh * follow[1] + now.cy})`);
        }
        if (s.n !== n && trail.current) {
          n = s.n;
          let pts = "";
          for (let i = 0; i < n; i++) pts += `${s.trail[i][0]},${-s.trail[i][1]} `;
          trail.current.setAttribute("points", pts + `${s.x},${-s.y}`);
        }
      }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [follow, span, route]);

  return (
    <svg ref={svg} className="floorplan" viewBox={follow ? `0 0 ${span} ${span / 2}` : box.join(" ")} preserveAspectRatio="xMidYMid meet" role="img" aria-label={label}>
      <g ref={world}>
        <path d={d} className="fp-wall" /><path d={d} className="fp-floor" />
        <path d={d.split("M")[1] ? `M${d.split("M")[1]}` : ""} className="fp-plan" />
        <polyline ref={trail} className="fp-trail" />
        <g transform={`translate(${route.finish[0]} ${-route.finish[1]})`}><circle r="0.750" className="fp-goal" /><circle r="0.300" className="fp-goal-dot" /></g>
        <g ref={chair}>
          <path d="M0.400 0 5.600 -1.150V1.150Z" className="fp-view" />
          <g ref={ask} className="fp-ask"><circle r="1" className={still ? "" : "ping"} /></g>
          <g className="fp-chair" transform={follow ? undefined : "scale(2)"}>
            <rect x="-0.620" y="-0.560" width="0.820" height="0.170" rx="0.080" /><rect x="-0.620" y="0.390" width="0.820" height="0.170" rx="0.080" />
            <rect x="0.420" y="-0.460" width="0.260" height="0.120" rx="0.060" /><rect x="0.420" y="0.340" width="0.260" height="0.120" rx="0.060" />
            <rect x="-0.520" y="-0.360" width="0.900" height="0.720" rx="0.140" className="seat" />
            <rect x="0.440" y="-0.260" width="0.280" height="0.520" rx="0.080" />
            <circle cx="-0.100" r="0.230" className="head" />
          </g>
        </g>
      </g>
    </svg>
  );
}
