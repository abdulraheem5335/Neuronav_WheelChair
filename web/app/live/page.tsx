import type { Metadata } from "next";
import { Live } from "@/components/Live";

export const metadata: Metadata = { title: "Live run" };
export default function Page() {
  return <div className="page live"><h1 className="sr">Live run</h1><Live /></div>;
}
