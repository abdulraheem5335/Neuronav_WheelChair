"use client";
import { motion } from "motion/react";
import { useRef, useState } from "react";
import clips from "@/public/data/vision.json";
import { pct } from "@/lib/format";

export function Vision() {
  const [c, setC] = useState(0), [k, setK] = useState(Math.floor((clips[0].probs.length * 2) / 3));
  const v = useRef<HTMLVideoElement>(null), raf = useRef(0);
  const clip = clips[c], p = clip.probs[Math.min(k, clip.probs.length - 1)], ob = clip.obstacle[Math.min(k, clip.probs.length - 1)];
  const tick = () => { if (v.current) setK(Math.min(clip.probs.length - 1, Math.floor(v.current.currentTime * clip.fps))); raf.current = requestAnimationFrame(tick); };
  const rows = [["Left", p[0]], ["Straight", p[1]], ["Right", p[2]], ["Obstacle", ob]] as const;
  return (
    <div className="vision">
      <div className="thumbs" role="group" aria-label="Clip">
        {clips.map((x, i) => <button key={x.id} aria-pressed={i === c} onClick={() => { cancelAnimationFrame(raf.current); setC(i); setK(Math.floor((x.probs.length * 2) / 3)); }}><img src={`/media/${x.id}.jpg`} alt="" width={160} height={90} />{x.name}</button>)}
      </div>
      <video key={clip.id} ref={v} src={`/media/${clip.id}.webm`} poster={`/media/${clip.id}.jpg`} muted playsInline loop controls preload="metadata"
        onPlay={() => { cancelAnimationFrame(raf.current); tick(); }} onPause={() => cancelAnimationFrame(raf.current)} onSeeked={() => v.current && setK(Math.floor(v.current.currentTime * clip.fps))} aria-label={`${clip.name}, with floor and openings marked`} />
      <dl className="paths">{rows.map(([n, x]) => <div key={n} data-warn={n === "Obstacle" && x > 0.5 ? "" : undefined}><dt>{n}</dt><dd>{pct(x)}<span><motion.i animate={{ scaleX: x }} transition={{ duration: 0.12 }} /></span></dd></div>)}</dl>
    </div>
  );
}
