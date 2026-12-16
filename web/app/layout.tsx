import type { Metadata } from "next";
import { Atkinson_Hyperlegible_Mono, Atkinson_Hyperlegible_Next } from "next/font/google";
import { Footer, Nav } from "@/components/Frame";
import { Motion } from "@/components/Motion";
import "./globals.css";

const sans = Atkinson_Hyperlegible_Next({ subsets: ["latin"], variable: "--sans" });
const mono = Atkinson_Hyperlegible_Mono({ subsets: ["latin"], variable: "--mono" });

export const metadata: Metadata = {
  title: { default: "NeuroNav", template: "%s | NeuroNav" },
  description: "A wheelchair steered by imagined movement, checked by a camera.",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body>
        <Motion>
          <a className="skip" href="#main">Skip to content</a>
          <Nav />
          <main id="main">{children}</main>
          <Footer />
        </Motion>
      </body>
    </html>
  );
}
