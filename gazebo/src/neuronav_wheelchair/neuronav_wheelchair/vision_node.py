"""The chair's eyes: SegFormer-B0 and the depth camera on the simulated chair.

SegFormer (mvp/neuronav/vision.py, unchanged) labels every pixel (ADE20K: floor, door, wall, person, ...).
  p = [p_left, p_straight, p_right]   is there a path that way?
      paths:=depth  (default) path_finder.py: a gap in the wall, wide enough, with floor in it
      paths:=doors  the MVP's rule: a door that touches the floor is a path (for comparison)
  obstacle                            how blocked the lane right ahead is (the MVP's rule)
The depth picture gets the noise of a real stereo depth camera and is used up to 8 m.
It processes the newest frame whenever the previous one is done (about 2 frames/s on a laptop
CPU) and publishes the raw per-frame result; the controller smooths it like the MVP's demo.

Needs torch + transformers + opencv, so it runs under the project's .venv Python (the launch
file starts it that way). The SegFormer weights come from the MVP's cache (mvp/data/models).

Subscribes  /wheelchair/camera/image, /wheelchair/camera/depth_image   sensor_msgs/Image
Publishes   /wheelchair/vision            std_msgs/String  {"p": [L, S, R], "obstacle": o, "gaps": [...], "t": sim time, "ms": ms}
            /wheelchair/vision/overlay    sensor_msgs/Image  camera + floor (green) / paths (yellow) / obstacles (red)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from neuronav_wheelchair import path_finder
from neuronav_wheelchair.live_files import live_dir, put_image
from neuronav_wheelchair.mvp_bridge import use_mvp

FLOOR, DOOR = (3, 28, 52, 6, 11), (14, 58)


class Vision(Node):
    def __init__(self):
        super().__init__("wheelchair_vision")
        root = use_mvp(self.declare_parameter("mvp_root", "").value)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")          # weights are already in the MVP's cache
        import cv2                                              # noqa: E402
        from neuronav.demo import _overlay                        # noqa: E402  (MVP code: its demo's drawing)
        from neuronav.vision import STRUCTURE, Segmenter, analyze
        self.cv2, self.analyze, self.structure, self.mvp_overlay = cv2, analyze, np.array(STRUCTURE), _overlay
        self.live = live_dir(root)
        self.rule = self.declare_parameter("paths", "depth").value
        self.depths, self.walls, self.rng = {}, (1.2, 1.2), np.random.default_rng(0)
        t0 = time.time()
        self.seg = Segmenter()
        self.get_logger().info(f"SegFormer-B0 loaded from {root / 'data' / 'models'} in {time.time() - t0:.1f} s")
        self.latest = None
        self.busy = False
        self.pub = self.create_publisher(String, "/wheelchair/vision", 10)
        self.ov_pub = self.create_publisher(Image, "/wheelchair/vision/overlay", 2)
        self.create_subscription(Image, "/wheelchair/camera/image", self.on_image, qos_profile_sensor_data)
        if self.rule == "depth":
            self.create_subscription(Image, "/wheelchair/camera/depth_image", self.on_depth, qos_profile_sensor_data)
        self.create_timer(0.05, self.process)

    def on_image(self, msg: Image):
        self.latest = msg

    def on_depth(self, msg: Image):
        self.depths[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = msg
        while len(self.depths) > 5:
            self.depths.pop(next(iter(self.depths)))

    def find_paths(self, msg: Image, lab):
        """The depth picture taken together with this colour picture -> open paths."""
        d = self.depths[(msg.header.stamp.sec, msg.header.stamp.nanosec)]
        dep = path_finder.add_noise(np.frombuffer(d.data, np.float32).reshape(d.height, d.width), self.rng)
        rows, cols = np.arange(d.height) * lab.shape[0] // d.height, np.arange(d.width) * lab.shape[1] // d.width
        r = path_finder.analyze(dep, np.isin(lab[rows[:, None], cols[None]], FLOOR), self.walls)
        self.walls = tuple(new if new is not None and 0.9 < new < 2.0 else old for new, old in zip(r.walls, self.walls))
        return r

    def process(self):
        if self.latest is None or self.busy:
            return
        if self.rule == "depth" and (self.latest.header.stamp.sec, self.latest.header.stamp.nanosec) not in self.depths:
            return                                                 # its depth picture is still on the way
        msg, self.latest, self.busy = self.latest, None, True
        try:
            t0 = time.time()
            cv2 = self.cv2
            rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            lab = self.seg(bgr)                                   # (180, 320), as in the MVP pipeline
            fv = self.analyze(lab)
            paths = self.find_paths(msg, lab) if self.rule == "depth" else None
            if paths is not None:
                fv.p, fv.openings = paths.p, []
            ms = (time.time() - t0) * 1000
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.pub.publish(String(data=json.dumps({"p": [round(float(x), 3) for x in fv.p],
                                                     "obstacle": round(float(fv.obstacle), 3),
                                                     "gaps": [dict(side=g.side, x=[round(g.x0, 2), round(g.x1, 2)], conf=round(g.conf, 2))
                                                              for g in paths.gaps] if paths else [],
                                                     "t": round(stamp, 2), "ms": round(ms)})))
            self.publish_overlay(bgr, lab, fv, msg.header, paths)
        finally:
            self.busy = False

    def publish_overlay(self, bgr, lab, fv, header, paths=None):
        """The MVP demo's drawing (floor green, obstacle pixels red, a box per detected opening with
        its confidence) plus a box around the obstacle pixels in the chair's lane."""
        cv2 = self.cv2
        h, w = bgr.shape[:2]
        ov = self.mvp_overlay(bgr, lab, fv.openings, fv.obstacle)
        for g in paths.gaps if paths else []:                  # every gap that counts as a path, standing in its wall
            q = path_finder.outline(g, paths, (h, w), last=self.walls) if g.conf >= 0.5 else None
            if q is None:
                continue
            q = q.round().astype(int)
            lay = ov.copy()
            cv2.fillPoly(lay, [q], (31, 200, 255))
            ov = cv2.addWeighted(lay, 0.35, ov, 0.65, 0)
            cv2.polylines(ov, [q], True, (31, 200, 255), 2, cv2.LINE_AA)
            text, u = f"path {'left' if g.side == 'L' else 'right'} {g.conf:.0%}", int(np.clip(q[:, 0].mean() - 45, 4, w - 118))
            v = int(np.clip(q[2:, 1].max() + 18, 40, h - 8))
            cv2.rectangle(ov, (u - 3, v - 13), (u + 114, v + 5), (31, 200, 255), -1)
            cv2.putText(ov, text, (u, v), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (28, 24, 17), 1, cv2.LINE_AA)
        # obstacle box: non-structure pixels inside the drivable lane, lower part of the image (MVP rule)
        sh, sw = lab.shape
        floor = np.isin(lab, FLOOR)
        obj = ~np.isin(lab, self.structure)
        y0 = int(0.55 * sh)
        cols = np.where(floor[y0:].any(0))[0]
        if len(cols) and fv.obstacle > 0.05:
            lo, hi = np.percentile(cols, [10, 90]).astype(int)
            roi = np.zeros_like(obj)
            roi[y0:, lo:hi + 1] = True
            ys, xs = np.where(obj & roi)
            if len(xs) > 15:
                # whole object: grow to all connected non-structure pixels it touches
                n, cc = cv2.connectedComponents(obj.astype(np.uint8), connectivity=8)
                ids = np.unique(cc[ys, xs])
                ys, xs = np.where(np.isin(cc, ids[ids > 0]))
                p0 = (int(xs.min() / sw * w), int(ys.min() / sh * h))
                p1 = (int((xs.max() + 1) / sw * w), int((ys.max() + 1) / sh * h))
                cv2.rectangle(ov, p0, p1, (40, 40, 230), 2)
                cv2.putText(ov, f"obstacle {fv.obstacle:.2f}", (p0[0], max(14, p0[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 230), 2, cv2.LINE_AA)
        txt = f"L {fv.p[0]:.2f}   S {fv.p[1]:.2f}   R {fv.p[2]:.2f}   obstacle {fv.obstacle:.2f}"
        bar = np.full((26, w, 3), 24, np.uint8)
        cv2.putText(bar, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ov = np.vstack([bar, ov])
        put_image(self.live / "camera.jpg", ov, cv2)            # for the dashboard
        if not self.ov_pub.get_subscription_count():
            return
        out = Image(header=header, height=ov.shape[0], width=w, encoding="bgr8", step=w * 3)
        out.data = ov.tobytes()
        self.ov_pub.publish(out)


def main():
    rclpy.init()
    node = Vision()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
