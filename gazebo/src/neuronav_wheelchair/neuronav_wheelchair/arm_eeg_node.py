"""The user's brain with the arm's models: prompted, four commands, all models vote.

When the chair prompts, the (simulated) user imagines for 4 s. What is played is a real trial of that person
(BCI IV-2a, day 2, runs 2 to 6; never used for training or calibration) of the movement they intend, or a real
pause if they intend nothing. At the end of the prompt every arm model votes live on that window
(mvp/arm_models). Between prompts nothing is decoded, only the signal heartbeat goes on.

Subscribes  /wheelchair/user_intent  String        left | right | feet | tongue | rest
            /wheelchair/prompt       String JSON   {"id": n}
            /wheelchair/status       String JSON   for the panel only
Publishes   /wheelchair/eeg_signal   Float32       4 Hz heartbeat: share of the current prompt recorded, 0 = idle
            /wheelchair/arm_votes    String JSON   {"id", "p5", "votes": {model: [left, right, feet, tongue]}, "ms"}
            /wheelchair/eeg_view     Image         EEG and votes (also live/eeg.jpg for the dashboard)
"""
from __future__ import annotations

import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

from neuronav_wheelchair.live_files import live_dir, put_image, put_json
from neuronav_wheelchair.mvp_bridge import use_mvp

LABEL = {"left": 0, "right": 1, "feet": 2, "tongue": 3}
NAMES4 = ("left", "right", "feet", "tongue")
PROMPT_S = 4.5
SHOW = {"C3": 7, "Cz": 9, "C4": 11}                       # position in the 22 channels of BCI IV-2a
W, H = 760, 400
# BGR
INK, MUTED, GRID = (20, 20, 20), (120, 120, 120), (228, 228, 224)
COL = {"left": (235, 99, 37), "right": (119, 39, 219), "feet": (110, 118, 15), "tongue": (6, 119, 217), "rest": (130, 130, 130)}


class ArmEeg(Node):
    def __init__(self):
        super().__init__("eeg_live")
        p = self.declare_parameter
        root = use_mvp(p("mvp_root", "").value)
        import cv2                                          # noqa: E402
        from arm_models.decoders import MODELS, TEST_RUNS, ArmDecoder, load_runs, trial_window   # noqa: E402
        self.cv2, self.live = cv2, live_dir(root)
        self.subject, model = p("subject", "A03").value, p("model", "all").value
        self.rng = np.random.default_rng(int(p("seed", 0).value))
        t0 = time.time()
        self.dec = ArmDecoder(self.subject, MODELS if model == "all" else (model,)).calibrate()
        self.pool = {k: [] for k in (*LABEL, "rest")}
        runs = load_runs(self.subject, "E")
        for r in TEST_RUNS:
            X, ts, ys = runs[r]
            for i, (t, lab) in enumerate(zip(ts, ys)):
                for kind, end in ((NAMES4[lab], 4.0), ("rest", 0.0)):
                    w = trial_window(X, t, end)
                    if w is not None:
                        self.pool[kind].append((w, f"run {r + 1}, trial {i + 1}"))
        self.order = {k: list(self.rng.permutation(len(v))) for k, v in self.pool.items()}
        self.dec.proba(self.pool["rest"][0][0][None])       # warm up
        self.intent, self.prompt, self.last, self.status = "rest", None, None, {}
        self.beat = self.create_publisher(Float32, "/wheelchair/eeg_signal", 10)
        self.pub = self.create_publisher(String, "/wheelchair/arm_votes", 10)
        self.view_pub = self.create_publisher(Image, "/wheelchair/eeg_view", 2)
        self.create_subscription(String, "/wheelchair/user_intent", lambda m: setattr(self, "intent", m.data.strip()), 10)
        self.create_subscription(String, "/wheelchair/prompt", self.on_prompt, 10)
        self.create_subscription(String, "/wheelchair/status", lambda m: setattr(self, "status", json.loads(m.data)), 10)
        self.create_timer(0.25, self.tick)
        self.get_logger().info(f"arm models ready for {self.subject}: {', '.join(self.dec.names)} "
                               f"({', '.join(f'{len(v)} {k}' for k, v in self.pool.items())} windows; {time.time() - t0:.0f} s)")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_prompt(self, msg: String):
        kind = self.intent if self.intent in self.pool else "rest"
        if not self.order[kind]:
            self.order[kind] = list(self.rng.permutation(len(self.pool[kind])))
        w, src = self.pool[kind][self.order[kind].pop()]      # every trial once before any is repeated
        self.prompt = dict(id=json.loads(msg.data)["id"], t0=self.now(), w=w, src=src, kind=kind)

    def tick(self):
        frac = 0.0
        if self.prompt:
            q = self.prompt
            frac = min(1.0, (self.now() - q["t0"]) / PROMPT_S)
            if frac >= 1.0:
                t = time.time()
                p, v = self.dec.proba(q["w"][None])
                self.last = dict(id=q["id"], p5=[round(float(x), 4) for x in p[0]], source=q["src"],
                                 votes={m: [round(float(x), 3) for x in a[0]] for m, a in v.items()},
                                 ms=round((time.time() - t) * 1000))
                self.pub.publish(String(data=json.dumps(self.last)))
                self.shown, self.prompt = q, None
        self.beat.publish(Float32(data=float(frac)))
        self.for_dashboard(frac)
        self.draw(frac)

    def for_dashboard(self, frac):
        """live/eeg.json: the recorded part of this prompt (C3, Cz, C4 at 62.5 Hz) and the last votes."""
        q = self.prompt or getattr(self, "shown", None)
        eeg = []
        if q is not None:
            w = q["w"][list(SHOW.values())]
            w = w - w.mean(1, keepdims=True)
            w = w / (np.percentile(np.abs(w), 98) + 1e-6)
            n = int(w.shape[1] * (frac if self.prompt else 1.0))
            w = w[:, :n - n % 4].reshape(3, -1, 4).mean(2)
            eeg = np.round(np.clip(w, -1.4, 1.4), 2).tolist()
        put_json(self.live / "eeg.json", dict(
            prompt=self.prompt and self.prompt["id"], progress=round(frac, 3), imagines=q and q["kind"],
            source=q and q["src"], channels=list(SHOW), samples=281, eeg=eeg, last=self.last))

    def draw(self, frac):
        cv2 = self.cv2
        img = np.full((H, W, 3), 250, np.uint8)

        def text(s, xy, scale=0.5, col=INK, th=1):
            cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

        q = self.prompt or getattr(self, "shown", None)
        text(f"EEG of {self.subject}", (14, 24), 0.55)
        if self.prompt:
            what = "imagines nothing" if q["kind"] == "rest" else f"imagines {q['kind'].upper()}"
            text(f"PROMPT {q['id']}: user {what}  ({q['src']})", (130, 24), 0.5, COL[q["kind"]], 1)
        else:
            text("no prompt: not listening", (130, 24), 0.5, MUTED)
        x0, x1 = 50, 440
        cv2.rectangle(img, (x0, 40), (x1, 46), GRID, -1)
        cv2.rectangle(img, (x0, 40), (x0 + int((x1 - x0) * frac), 46), COL["feet"], -1)
        if q is not None:
            n = max(2, int(q["w"].shape[1] * (frac if self.prompt else 1.0)))
            w = q["w"][list(SHOW.values())]
            w = w - w.mean(1, keepdims=True)
            scale = 32 / (np.percentile(np.abs(w), 98) + 1e-6)
            xs = np.linspace(x0, x1, w.shape[1]).astype(int)
            for k, name in enumerate(SHOW):
                yc = 100 + k * 90
                pts = np.stack([xs[:n], (yc - np.clip(w[k, :n] * scale, -42, 42)).astype(int)], 1)
                cv2.polylines(img, [pts], False, (60, 60, 60), 1, cv2.LINE_AA)
                text(name, (12, yc + 5), 0.5, MUTED)
        text("4.5 s window of this prompt", (x0, 345), 0.42, MUTED)
        bx = 470
        if self.last:
            text(f"Votes on prompt {self.last['id']}", (bx, 60), 0.5)
            for k, (m, v) in enumerate(self.last["votes"].items()):
                i, y = int(np.argmax(v)), 76 + k * 28
                text(m, (bx, y + 13), 0.42, MUTED)
                cv2.rectangle(img, (bx + 112, y), (bx + 202, y + 16), GRID, -1)
                cv2.rectangle(img, (bx + 112, y), (bx + 112 + int(90 * v[i]), y + 16), COL[NAMES4[i]], -1)
                text(f"{NAMES4[i]} {v[i]:.2f}", (bx + 208, y + 13), 0.42)
            text("Together", (bx, 268), 0.5)
            for k, (n5, v) in enumerate(zip(("left", "right", "nothing", "feet", "tongue"), self.last["p5"])):
                y = 278 + k * 20
                text(n5, (bx, y + 11), 0.42, MUTED)
                cv2.rectangle(img, (bx + 70, y), (bx + 202, y + 13), GRID, -1)
                cv2.rectangle(img, (bx + 70, y), (bx + 70 + int(132 * v), y + 13), COL["rest" if n5 == "nothing" else n5], -1)
                text(f"{v:.2f}", (bx + 208, y + 11), 0.42)
        put_image(self.live / "eeg.jpg", img, cv2)
        if self.view_pub.get_subscription_count():
            out = Image(height=H, width=W, encoding="bgr8", step=W * 3)
            out.header.stamp = self.get_clock().now().to_msg()
            out.data = img.tobytes()
            self.view_pub.publish(out)


def main():
    rclpy.init()
    node = ArmEeg()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:                              # a message cut off by the shutdown
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
