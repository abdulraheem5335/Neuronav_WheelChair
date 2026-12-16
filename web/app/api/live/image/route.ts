import { readFile } from "node:fs/promises";
import path from "node:path";
import { LIVE } from "@/lib/server";

export const dynamic = "force-dynamic";

export async function GET(req: Request) {
  const name = new URL(req.url).searchParams.get("name");
  if (name !== "camera" && name !== "eeg") return new Response(null, { status: 404 });
  try {
    const body = await readFile(path.join(LIVE, `${name}.jpg`));
    return new Response(new Uint8Array(body), { headers: { "content-type": "image/jpeg", "cache-control": "no-store" } });
  } catch { return new Response(null, { status: 404 }); }
}
