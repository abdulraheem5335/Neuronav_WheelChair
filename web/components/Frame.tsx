"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "motion/react";
import { useEffect, useState } from "react";

const PAGES = [["/technology", "Technology"], ["/results", "Results"], ["/live", "Live run"]] as const;

function Mark() {
  return (
    <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden>
      <rect width="32" height="32" rx="5" fill="var(--yellow)" />
      <path d="M9 25V14h13M16.500 8 22.500 14l-6 6" fill="none" stroke="var(--ink)" strokeWidth="3.600" />
    </svg>
  );
}

export function Nav() {
  const path = usePathname();
  const [running, setRunning] = useState(false);
  useEffect(() => {
    const check = () => fetch("/api/live").then((r) => r.json()).then((d) => setRunning(d.running)).catch(() => setRunning(false));
    check();
    const id = setInterval(check, 5000);
    return () => clearInterval(id);
  }, []);
  return (
    <header className="nav">
      <div className="wrap">
        <Link href="/" className="brand"><Mark />NeuroNav</Link>
        <nav aria-label="Main">
          {PAGES.map(([href, name]) => (
            <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>
              {name}
              {href === "/live" && running && <i className="on-air" title="A simulation is running" />}
              {path === href && <motion.i layoutId="nav-line" className="nav-line" transition={{ duration: 0.4 }} />}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}

export function Footer() {
  return (
    <footer className="footer">
      <div className="wrap">
        <div>
          <p className="footer-name">NeuroNav</p>
          <p>Final year project. A research prototype, not a medical device.</p>
        </div>
        <div>
          <p>Brain recordings: BCI Competition IV 2a and PhysioNet EEG Motor Movement/Imagery.</p>
          <p>Corridor video: Pexels. Vision model: SegFormer-B0, trained on ADE20K.</p>
        </div>
      </div>
    </footer>
  );
}
