import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { GAZEBO } from "@/lib/server";

export const dynamic = "force-dynamic";

/** Finished runs that have a command log; ?id=<file name> returns one of them. */
export async function GET(req: Request) {
  const id = new URL(req.url).searchParams.get("id");
  const files = (await readdir(GAZEBO).catch(() => [])).filter((f) => f.endsWith(".json")).sort().reverse();
  const read = async (f: string) => JSON.parse(await readFile(path.join(GAZEBO, f), "utf8"));
  if (id) {
    if (!files.includes(`${id}.json`)) return new Response(null, { status: 404 });
    const r = await read(`${id}.json`);
    const c: string[] = r.trace_cols;
    const at = ["t", "x", "y", "yaw", "v_cmd"].map((k) => c.indexOf(k));
    return Response.json({ ...r, trace: r.trace.map((t: number[]) => at.map((i) => t[i])) });
  }
  const runs = await Promise.all(files.map(async (f) => {
    try {
      const r = await read(f);
      return r.commands && { id: f.slice(0, -5), subject: r.subject, model: r.model, time: r.time, junction_acc: r.junction_acc, junctions: r.junctions.length };
    } catch { return null; }
  }));
  return Response.json(runs.filter(Boolean));
}
