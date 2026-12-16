import { readFile } from "node:fs/promises";
import path from "node:path";
import { LIVE } from "@/lib/server";

export const dynamic = "force-dynamic";

const json = async (name: string) => {
  try { return JSON.parse(await readFile(path.join(LIVE, name), "utf8")); } catch { return null; }
};

/** What the running simulation last wrote (see gazebo/.../live_files.py). */
export async function GET() {
  const status = await json("status.json");
  const running = !!status && Date.now() / 1000 - status.wall < 5;
  if (!running) return Response.json({ running });
  const [eeg, route, text] = await Promise.all([
    status.model === "mvp" ? null : json("eeg.json"), json("route.json"), readFile(path.join(LIVE, "commands.jsonl"), "utf8").catch(() => ""),
  ]);
  const log = text.split("\n").flatMap((l) => { try { return l ? [JSON.parse(l)] : []; } catch { return []; } });
  return Response.json({ running, status, eeg, route, log });
}
