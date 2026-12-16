"use client";
import { motion, useScroll, useTransform } from "motion/react";
import { useRef, useState } from "react";

export function Video({ src, poster, label }: { src: string; poster: string; label: string }) {
  const box = useRef<HTMLDivElement>(null), v = useRef<HTMLVideoElement>(null);
  const [on, setOn] = useState(false);
  const { scrollYProgress } = useScroll({ target: box, offset: ["start end", "center center"] });
  const scale = useTransform(scrollYProgress, [0, 1], [0.86, 1]);
  return (
    <motion.div ref={box} className="video" style={{ scale }}>
      <video ref={v} src={src} poster={poster} controls={on} preload="none" playsInline onPlay={() => setOn(true)} aria-label={label} />
      {!on && <button onClick={() => v.current?.play()}><span><svg viewBox="0 0 20 20" width="20" height="20" aria-hidden><path d="M5 2.500 17 10 5 17.500Z" fill="currentColor" /></svg></span>Play the demo, 64 s</button>}
    </motion.div>
  );
}
