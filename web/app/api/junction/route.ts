import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import { MVP } from "@/lib/server";

const run = promisify(execFile);
const PYTHON = [process.env.NEURONAV_PYTHON, path.join(MVP, ".venv/bin/python"), path.join(MVP, "../.venv/bin/python"), path.join(MVP, ".venv/Scripts/python.exe")]
  .find((p): p is string => !!p && existsSync(/* turbopackIgnore: true */ p));

/** One approach to a junction, computed by the MVP's own Python code (scripts/junction.py). */
export async function POST(req: Request) {
  const q = await req.json().catch(() => null);
  const branches = ["L", "S", "R"].filter((b) => q?.branches?.includes?.(b));
  const ok = q && /^A0[1-9]$/.test(q.user) && branches.includes(q.target) && Number.isInteger(q.seed) && q.seed >= 0 && q.seed < 1000;
  if (!ok) return Response.json({ error: "Choose a person, at least one path and where the user wants to go." }, { status: 400 });
  if (!PYTHON) return Response.json({ error: "Python was not found. Set NEURONAV_PYTHON to the project's Python." }, { status: 500 });
  const vision = Object.fromEntries(branches.map((b) => [b, Math.min(1, Math.max(0.15, Number(q.vision?.[b]) || 0.8))]));
  try {
    const arg = JSON.stringify({ user: q.user, target: q.target, seed: q.seed, branches, vision });
    const { stdout } = await run(PYTHON, [path.join(MVP, "web", "scripts", "junction.py"), arg], { timeout: 20000, maxBuffer: 1 << 24 });
    return Response.json(JSON.parse(stdout));
  } catch {
    return Response.json({ error: "The simulation did not finish. Check that the decoder outputs are in outputs/decoders." }, { status: 500 });
  }
}
