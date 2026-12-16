"""The user's brain, live: real EEG from BCI IV-2a decoded every 0.25 s by the MVP's EEGNet.

The EEG is one person's evaluation-day recording (22 channels, resampled to 128 Hz, causal
4-38 Hz band-pass, exactly as the MVP prepares it). What is played depends on what the
(simulated) user intends, like the MVP's demo (neuronav.demo.EEGStream):
  * riding along: real rest periods of that recording, segment after segment;
  * deciding to turn: a real left- or right-hand imagery trial of that person, starting
    0.5 s before its cue (the natural ramp from "not yet" to "imagining"), then the imagery
    part of further trials of the same hand for as long as the user keeps imagining.
Every 0.25 s the last 2 s window goes through the person's trained decoder (EEGNet,
Euclidean alignment, temperature calibrated on day 1): nothing is precomputed.

Subscribes  /wheelchair/user_intent  std_msgs/String             rest | left | right
            /wheelchair/status       std_msgs/String (JSON)      for the panel only
Publishes   /wheelchair/eeg_probs    std_msgs/Float32MultiArray  [p_left, p_right, p_rest]
            /wheelchair/eeg_view     sensor_msgs/Image           EEG traces + decoder + decision panel
"""
from __future__ import annotations

import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String

from neuronav_wheelchair.live_files import live_dir, put_image
from neuronav_wheelchair.mvp_bridge import use_mvp

SHOW = ("C3", "Cz", "C4")
W, H = 760, 420


class EegLive(Node):
    def __init__(self):
        super().__init__("eeg_live")
        p = self.declare_parameter
        self.live = live_dir(use_mvp(p("mvp_root", "").value))
        import cv2                                                   # noqa: E402
        from neuronav.config import CFG                              # noqa: E402  (MVP code)
        from neuronav.demo import load_decoder
        from neuronav.eeg import BNCI_CHANNELS, load_bnci, rest_stream_windows, stream_windows
        self.cv2, self.stream_windows = cv2, stream_windows
        self.subject = p("subject", "A03").value
        self.rng = np.random.default_rng(int(p("seed", 0).value))
        t0 = time.time()
        self.dec, meta = load_decoder(self.subject)
        if not p("calibrated", True).value:
            self.dec.temperature = 1.0                       # ablation: no temperature scaling
        sess = load_bnci(int(self.subject[1:]), "E")
        self.fs = CFG.eeg.fs
        self.ch = [BNCI_CHANNELS.index(c) for c in SHOW]
        test = list(range(1, len(sess.runs)))          # run 1 is left out, as in the MVP's streams
        self.runs = sess.runs
        segs = [(ri, s, e) for ri in test for s, e in sess.runs[ri].rest]
        self.rest = []
        for i in self.rng.permutation(len(segs)):
            ri, s, e = segs[i]
            self.rest += list(rest_stream_windows(sess.runs[ri], (s, e)))
        self.trials = {c: [(ri, cue) for ri in test for cue, lab in zip(sess.runs[ri].cues, sess.runs[ri].labels)
                           if lab == c] for c in (0, 1)}
        self.rest_i = int(self.rng.integers(len(self.rest)))
        self.mode, self.cls, self.buf, self.info = "rest", None, [], "resting"
        self.intent = "rest"
        self.window = None
        self.p = np.array([1 / 3] * 3)
        self.p_hist = []
        self.status = {}
        self.pub = self.create_publisher(Float32MultiArray, "/wheelchair/eeg_probs", 10)
        self.view_pub = self.create_publisher(Image, "/wheelchair/eeg_view", 2)
        self.create_subscription(String, "/wheelchair/user_intent", self.on_intent, 10)
        self.create_subscription(String, "/wheelchair/status", lambda m: setattr(self, "status", json.loads(m.data)), 10)
        self.create_timer(CFG.eeg.step_s, self.tick)
        acc = meta.get("test_calibrated", {}).get("acc_lr")
        self.get_logger().info(
            f"live EEG: {self.subject} day 2, {len(self.rest)} rest windows, {len(self.trials[0])} left / "
            f"{len(self.trials[1])} right trials; EEGNet left/right accuracy {acc:.2f}; loaded in {time.time() - t0:.1f} s")

    # ---------------------------------------------------------------- the user's brain
    def on_intent(self, msg: String):
        it = msg.data.strip()
        if it == self.intent:
            return
        self.intent = it
        if it in ("left", "right"):
            self.mode, self.cls, self.buf = "mi", 0 if it == "left" else 1, []
            self._next_trial(first=True)
        else:
            self.mode, self.cls, self.buf, self.info = "rest", None, [], "resting"

    def _next_trial(self, first: bool):
        ri, cue = self.trials[self.cls][int(self.rng.integers(len(self.trials[self.cls])))]
        w, _ = self.stream_windows(self.runs[ri], cue)
        self.buf = list(w if first else w[4:])             # later trials: skip the pre-cue part
        self.info = f"imagining {'LEFT' if self.cls == 0 else 'RIGHT'} hand  (real trial: run {ri + 1}, cue {cue / self.fs:.0f} s)"

    def next_window(self) -> np.ndarray:
        if self.mode == "mi":
            if not self.buf:
                self._next_trial(first=False)
            return self.buf.pop(0)
        w = self.rest[self.rest_i % len(self.rest)]
        self.rest_i += 1
        return w

    def tick(self):
        self.window = self.next_window()
        self.p = self.dec.proba(self.window[None])[0]           # live decoding (EA + EEGNet + temperature)
        self.pub.publish(Float32MultiArray(data=[float(x) for x in self.p]))
        self.p_hist = (self.p_hist + [self.p.copy()])[-40:]
        self.publish_view()

    # ---------------------------------------------------------------- panel
    def publish_view(self):
        cv2 = self.cv2
        img = np.full((H, W, 3), 250, np.uint8)
        # BGR (OpenCV): the site's palette -- left blue, right pink, accent teal
        ink, muted, teal = (20, 20, 20), (120, 120, 120), (110, 118, 15)
        cols = {"left": (235, 99, 37), "right": (119, 39, 219), "rest": (100, 100, 100)}

        def text(s, xy, scale=0.5, col=ink, th=1):
            cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

        mi = self.mode == "mi"
        text(f"EEG  {self.subject}  (BCI IV-2a, day 2, live decoding)", (14, 24), 0.55, ink, 1)
        text("User: " + self.info, (14, 48), 0.5, cols["left" if self.cls == 0 else "right"] if mi else muted, 1)
        # traces: the 2 s window the decoder is reading
        x0, x1, y0 = 60, 470, 70
        w = self.window[self.ch]
        t = np.linspace(x0, x1, w.shape[1]).astype(int)
        for k, name in enumerate(SHOW):
            yc = y0 + 45 + k * 80
            sig = w[k] / (np.percentile(np.abs(w), 98) + 1e-6) * 32
            pts = np.stack([t, (yc - sig).astype(int)], 1)
            cv2.polylines(img, [pts], False, (40, 40, 40), 1, cv2.LINE_AA)
            text(name, (14, yc + 5), 0.5, muted)
        text("last 2 s (decoder input)", (x0, y0 + 255), 0.42, muted)
        # decoder output now
        bx = 500
        text("Decoder now", (bx, 88), 0.5, ink)
        for k, (lab, v) in enumerate(zip(("left", "right", "rest"), self.p)):
            y = 104 + k * 30
            cv2.rectangle(img, (bx + 52, y), (bx + 52 + 150, y + 18), (228, 228, 224), -1)
            cv2.rectangle(img, (bx + 52, y), (bx + 52 + int(150 * v), y + 18), cols[lab], -1)
            text(lab, (bx, y + 14), 0.45, muted)
            text(f"{v:.2f}", (bx + 208, y + 14), 0.45, ink)
        # decoder history (last 10 s)
        hy0, hy1 = 214, 284
        cv2.rectangle(img, (bx, hy0), (bx + 240, hy1), (240, 240, 236), -1)
        cv2.line(img, (bx, hy1 - int(0.5 * (hy1 - hy0))), (bx + 240, hy1 - int(0.5 * (hy1 - hy0))), (220, 220, 216), 1)
        if len(self.p_hist) > 1:
            P = np.array(self.p_hist)
            xs = np.linspace(bx, bx + 240, 40)[-len(P):].astype(int)
            for c, lab in ((0, "left"), (1, "right")):
                pts = np.stack([xs, (hy1 - P[:, c] * (hy1 - hy0)).astype(int)], 1)
                cv2.polylines(img, [pts], False, cols[lab], 2, cv2.LINE_AA)
        text("left / right, last 10 s", (bx, hy1 + 16), 0.42, muted)
        # decision layer
        st = self.status
        cv2.line(img, (14, 340), (W - 14, 340), (220, 220, 216), 1)
        if st:
            br, post = st.get("branches", []), st.get("posterior", [])
            text(f"Junction {st.get('junction')}   {st.get('dist', 0):.1f} m ahead   speed limit {st.get('v_lim', 0):.2f} m/s"
                 f"   user wants {st.get('target')}", (14, 362), 0.48, ink)
            x = 14
            for b, v in zip(br, post if len(post) == len(br) else [None] * len(br)):
                if v is None:
                    continue
                text(f"{b}", (x, 395), 0.5, ink)
                cv2.rectangle(img, (x + 18, 382), (x + 18 + 120, 398), (228, 228, 224), -1)
                cv2.rectangle(img, (x + 18, 382), (x + 18 + int(120 * v), 398), teal, -1)
                text(f"{v:.2f}", (x + 144, 395), 0.42, ink)
                x += 200
            com = st.get("committed")
            text(f"COMMITTED {com}" if com else "listening...", (W - 170, 395), 0.55, teal if com else muted, 2 if com else 1)
        put_image(self.live / "eeg.jpg", img, cv2)              # for the dashboard
        if not self.view_pub.get_subscription_count():
            return
        out = Image(height=H, width=W, encoding="bgr8", step=W * 3)
        out.header.stamp = self.get_clock().now().to_msg()
        out.data = img.tobytes()
        self.view_pub.publish(out)


def main():
    rclpy.init()
    node = EegLive()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
