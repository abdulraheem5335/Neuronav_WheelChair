"""Closed-loop wheelchair: the MVP's decision layer driving a simulated chair in Gazebo.

Every 0.25 s an EEG output arrives (bci_replay_node). The decision step is the MVP's
run_junction logic (mvp/neuronav/sim.py) for the chosen method, but distance, speed and time
now come from the chair actually moving:

  ours          accumulate evidence from the moment the junction is seen, speed follows
                confidence, stop only if still unsure at the junction           (MVP method)
  ours_nopace   same, constant speed until it must stop                         (ablation)
  ours_novision same, without the vision prior                                  (ablation)
  stop_decide   drive to the junction, stop, then listen until sure    (Perrin / Heskebeck)
  vanacker      one EEG window x vision, read on arrival, constant speed      (Vanacker 2007)

Driving (20 Hz) follows the corridor centre line on a known floor map (pure pursuit) and turns
on the spot at junctions. A laser safety layer stops the chair before it touches anything,
whatever the brain says, and slows it near obstacles (the MVP's speed() obstacle term).
No signal, no movement: if the decoder output, the laser or the chair's position stops arriving,
the chair stops, in every phase, and continues only when the signal is back.
A wrong choice is driven for real: into a dead end (or up to a wall), then back, costing time.

Subscribes  /wheelchair/pose (Odometry), /wheelchair/scan (LaserScan), /wheelchair/eeg_probs
Publishes   /wheelchair/cmd_vel (Twist), /wheelchair/user_intent (String),
            /wheelchair/status (String, JSON, 4 Hz)
Writes      <out_dir>/<stamp>_<subject>_<method>_route<r>.json when the route is finished (launch: <mvp>/outputs/gazebo)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String

from neuronav_wheelchair import model as chair
from neuronav_wheelchair.live_files import live_dir, put_json
from neuronav_wheelchair.mvp_bridge import load_user, use_mvp

STEP = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
METHODS = ("ours", "ours_nopace", "ours_novision", "ours_raw", "stop_decide", "vanacker")
CLS = {"L": 0, "R": 1, "S": 2}
FRONT_X = 0.53            # front of the footprint in base_link (m)
HALF_W = 0.33
LOOK = 1.0                # pure-pursuit lookahead (m)
ARRIVE = 0.05             # m, "has reached the stopping point" tolerance (speed -> 0 there)
EEG_TIMEOUT = 1.0         # s without a decoder output -> stop (one arrives every 0.25 s)
SENSOR_TIMEOUT = 0.5      # s without a laser scan or chair position -> stop
STUB_PROBE = 1.4          # how far a wrong choice drives into a dead end before turning back


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Controller(Node):
    def __init__(self):
        super().__init__("wheelchair_controller")
        p = self.declare_parameter
        root = use_mvp(p("mvp_root", "").value)
        from neuronav.config import CFG          # noqa: E402  (MVP code)
        from neuronav.fusion import BranchFusion, speed
        self.CFG, self.BranchFusion, self.speed_fn = CFG, BranchFusion, speed

        self.live, self.cmd_log = live_dir(root), []         # for the dashboard
        (self.live / "commands.jsonl").write_text("")
        self.method = p("method", "ours").value
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.subject = p("subject", "A03").value
        self.route = json.loads(Path(p("route_file", "").value).read_text())
        put_json(self.live / "route.json", self.route)
        self.out_dir = Path(p("out_dir", "outputs/gazebo").value).expanduser()
        self.shutdown_on_finish = bool(p("shutdown_on_finish", False).value)
        self.vision_src = p("vision", "script").value       # script = the benchmark's values | segformer = camera
        if self.vision_src not in ("script", "segformer"):
            raise ValueError("vision must be script or segformer")
        self.paths_rule = p("paths", "doors").value if self.vision_src == "segformer" else "script"
        self.doors = p("doors", "open").value
        self.vis_ema = None          # smoothed camera reading for the junction ahead (MVP demo: 0.7 old + 0.3 new)
        self.vis_obstacle = 0.0
        self.vis_frames = 0
        self.rng = np.random.default_rng(int(p("seed", 0).value) + 7)

        _, self.prior, meta, chosen = load_user(root, self.subject)
        if chosen:   # the MVP's leave-one-user-out settings for this user (never tuned on them)
            CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = chosen
        self.dec_acc = meta.get("test_calibrated", {}).get("acc_lr")
        self.m, self.f = CFG.motion, CFG.fusion

        self.pose = None            # x, y, yaw
        self.scan_pts = None        # (n, 2) in base_link
        self.obstacle = 0.0
        self.front_clear = 99.0
        self.min_clear = 99.0
        self.v_lim = 0.0
        self.intent = "rest"
        self.k = -1
        self.results: list[dict] = []
        self.done = False
        self.t_route0 = None
        self.safety_stops = 0
        self._safety_prev = False
        self.last_rx: dict[str, float] = {}     # input -> time of its last message
        self.lost: list[str] = []               # inputs that are missing right now
        self.signal_stops = 0
        self.mode = "track"
        self.phase = "idle"
        self.trace: list = []
        self._last_cmd = (0.0, 0.0)

        self.cmd_pub = self.create_publisher(Twist, "/wheelchair/cmd_vel", 10)
        self.intent_pub = self.create_publisher(String, "/wheelchair/user_intent", 10)
        self.status_pub = self.create_publisher(String, "/wheelchair/status", 10)
        self.log_pub = self.create_publisher(String, "/wheelchair/command_log", 10)
        self.create_subscription(Odometry, "/wheelchair/pose", self.on_pose, 10)
        self.create_subscription(LaserScan, "/wheelchair/scan", self.on_scan, 10)
        self.create_subscription(Float32MultiArray, "/wheelchair/eeg_probs", self.on_eeg, 10)
        if self.vision_src == "segformer":
            self.create_subscription(String, "/wheelchair/vision", self.on_vision, 10)
        self.create_timer(0.05, self.drive)
        js = self.route["junctions"]
        self.get_logger().info(
            f"{self.method} | {self.subject} (decoder L/R acc {self.dec_acc}) | route {self.route['route_seed']}: "
            + " ".join(f"{''.join(j['branches'])}->{j['target']}" for j in js)
            + f" | fusion lambda={self.f.evidence_scale} hazard={self.f.hazard} commit={self.f.commit_p}"
            + f" | vision: {self.vision_src}")

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def write_log(self, e: dict):
        """One line of the command log: topic, terminal, dashboard file and, at the end, the run file."""
        e = dict(t=round(self.now() - (self.t_route0 or self.now()), 1), clock=time.strftime("%H:%M:%S"), junction=self.k, **e)
        self.cmd_log.append(e)
        line = json.dumps(e)
        self.log_pub.publish(String(data=line))
        with open(self.live / "commands.jsonl", "a") as f:
            f.write(line + "\n")
        if e["kind"] == "command":
            self.get_logger().info(f"[{e['t']:6.1f} s] {e['result']:8s} {e['command'] or '-':11s} | imagined {e['imagined']}"
                                   f" ({e['confidence']:.0%}) | {e['reason']}")

    def note(self, text: str):
        self.write_log(dict(kind="event", text=text))

    def publish_status(self, d: dict):
        d = {"method": self.method, "subject": self.subject, "vision_src": self.vision_src, "signal_lost": self.lost,
             "t": round(self.now() - (self.t_route0 or self.now()), 1), "done": self.done,
             "pose": self.pose and [round(float(v), 3) for v in self.pose], **d}
        self.status_pub.publish(String(data=json.dumps(d)))
        put_json(self.live / "status.json", {**d, "model": getattr(self, "model", "mvp"), "wall": time.time()})

    def set_intent(self, it: str):
        self.intent = it
        self.intent_pub.publish(String(data=it))

    def J(self):
        return self.route["junctions"][self.k] if 0 <= self.k < len(self.route["junctions"]) else None

    def start_junction(self, k: int, from_pt):
        """Begin the approach to junction k (or to the finish when k == len)."""
        self.k = k
        self.t_j0 = self.now()
        self.seg = (np.array(from_pt, float), np.array(self.J()["centre"] if self.J() else self.route["finish"], float))
        self.phase = "approach" if self.J() else "finish"
        self.mode = "track"
        if not self.J():
            return
        j = self.J()
        self.st = dict(seen_t=None, mi_on=False, committed=False, choice=None, t_commit=None, d_commit=None,
                       wait=0.0, stops=0, stopped_prev=False, timeout=False, post=[1.0],
                       j_start=float(self.rng.uniform(1.5, 4.0)), min_clear=99.0, recovered=False)
        self.vis_ema = None
        self.fusion = self.BranchFusion(self.vision_now(), self.prior, use_vision=(self.method != "ours_novision"))
        self.v_lim = self.m.v_cruise
        self.set_intent("rest")

    def vision_now(self) -> dict:
        """What vision currently reports for the junction ahead."""
        if self.vision_src == "script":
            return dict(self.J()["vision"])
        if self.vis_ema is None:
            return {"S": 1.0}       # nothing seen yet: only the corridor ahead (turn evidence is still kept)
        return {"L": float(self.vis_ema[0]), "S": float(self.vis_ema[1]), "R": float(self.vis_ema[2])}

    def on_vision(self, msg: String):
        v = json.loads(msg.data)
        p = np.asarray(v["p"], float)
        self.vis_ema = p if self.vis_ema is None else 0.7 * self.vis_ema + 0.3 * p
        self.vis_obstacle = float(v["obstacle"])
        self.vis_frames += 1

    def dist_to_junction(self) -> float:
        j = self.J()
        hx, hy = STEP[j["heading"]]
        return (j["centre"][0] - self.pose[0]) * hx + (j["centre"][1] - self.pose[1]) * hy

    # ------------------------------------------------------------------ sensors
    def missing_inputs(self) -> list[str]:
        t = self.now()
        limits = {"EEG": EEG_TIMEOUT, "laser": SENSOR_TIMEOUT, "position": SENSOR_TIMEOUT}
        return [k for k, lim in limits.items() if t - self.last_rx.get(k, -1e9) > lim]

    def signal_ok(self) -> bool:
        """False (and the chair is held) while any input is missing."""
        lost = self.missing_inputs()
        if lost != self.lost:
            if lost:
                self.signal_stops += not self.lost
                self.get_logger().warning(f"SIGNAL LOST ({', '.join(lost)}): chair stopped")
                self.note(f"signal lost ({', '.join(lost)}): chair stopped")
            else:
                self.get_logger().info("signal back: continuing")
                self.note("signal back: continuing")
            self.lost = lost
            self.publish_status({"junction": self.k, "phase": self.phase, "v_lim": 0.0 if lost else round(self.v_lim, 2),
                                 "state": "stopped: signal lost" if lost else "driving"})
        if lost:
            self._last_cmd = (0.0, 0.0)
            self.cmd_pub.publish(Twist())
        return not lost

    def on_pose(self, msg: Odometry):
        self.last_rx["position"] = self.now()
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def on_scan(self, msg: LaserScan):
        self.last_rx["laser"] = self.now()
        r = np.asarray(msg.ranges, float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r) & (r > msg.range_min) & (r < msg.range_max)
        x = chair.LASER_X + r[ok] * np.cos(a[ok])
        y = r[ok] * np.sin(a[ok])
        own = (x < FRONT_X + 0.03) & (x > -0.5) & (np.abs(y) < HALF_W + 0.02)   # the chair itself
        x, y = x[~own], y[~own]
        if not len(x):
            self.obstacle, self.front_clear = 0.0, 99.0
            return
        # clearance to the chair's footprint rectangle
        dx = np.maximum(np.maximum(x - FRONT_X, -0.45 - x), 0)
        dy = np.maximum(np.abs(y) - HALF_W, 0)
        c = float(np.hypot(dx, dy).min())
        self.min_clear = min(self.min_clear, c)
        if self.J() is not None and hasattr(self, "st"):
            self.st["min_clear"] = min(self.st["min_clear"], c)
        ahead = (x > FRONT_X) & (np.abs(y) < HALF_W + 0.12)
        self.front_clear = float((x[ahead] - FRONT_X).min()) if ahead.any() else 99.0
        # the MVP's obstacle score: something in or near the chair's lane, the closer the stronger
        lane = (x > FRONT_X) & (np.abs(y) < 0.9)
        dl = float((x[lane] - FRONT_X).min()) if lane.any() else 99.0
        self.obstacle = float(np.clip((2.5 - dl) / 2.0, 0, 1)) if self.phase in ("approach", "finish") else 0.0

    # ------------------------------------------------------------------ decision (4 Hz, per EEG window)
    def on_eeg(self, msg: Float32MultiArray):
        if len(msg.data) != 3 or not np.all(np.isfinite(msg.data)):
            return                                    # not a usable decoder output: counts as no signal
        self.last_rx["EEG"] = self.now()
        if self.pose is None or self.done:
            return
        if self.k < 0:
            self.t_route0 = self.now()
            self.start_junction(0, self.route["start"])
            return
        j = self.J()
        if j is None or self.phase != "approach":
            return
        s, m, f = self.st, self.m, self.f
        p = np.asarray(msg.data, float)
        d = self.dist_to_junction()
        t = self.now() - self.t_j0
        want_mi = j["target"] != "S"
        if d <= m.perception_range and s["seen_t"] is None:
            s["seen_t"] = t
        # --- the user decides when to start imagining (same rules as the MVP benchmark)
        if want_mi and not s["mi_on"] and not s["committed"]:
            if self.method == "stop_decide":
                start = s["wait"] >= m.reaction_s
            elif self.method == "vanacker":
                start = d <= s["j_start"]
            else:
                start = s["seen_t"] is not None and t - s["seen_t"] >= m.reaction_s
            if start:
                self.set_intent("left" if j["target"] == "L" else "right")
                s["mi_on"] = True
        post = np.ones(1)
        vis = self.vision_now()
        if self.vision_src != "script" and not s["committed"]:
            self.fusion.set_vision(vis)                          # the camera keeps looking (MVP demo)
        if self.method == "vanacker":
            v = m.v_cruise
            if d <= 0 and not s["committed"]:
                br = self.fusion.branches
                idx = [CLS[b] for b in br]
                sc = np.log(np.array([max(vis.get(b, 0.0), 1e-3) for b in br])) + np.log(np.clip(p[idx], 1e-6, 1)) - np.log(self.prior[idx])
                self.commit(br[int(np.argmax(sc))], t, d)
        else:
            if self.method == "stop_decide":
                active = d <= m.d_safe + ARRIVE and s["wait"] >= m.reaction_s
            else:
                active = s["seen_t"] is not None
            if active and not s["committed"]:
                post = self.fusion.update(p, dist=d)
                if self.fusion.committed:
                    self.commit(self.fusion.committed, t, d)
            elif s["seen_t"] is not None:
                post = self.fusion.posterior()
            if self.method == "stop_decide":
                v = m.v_cruise if s["committed"] else min(m.v_cruise, math.sqrt(2 * m.a_brake * max(d - m.d_safe, 0)))
            else:
                v = self.speed_fn(post, s["committed"], d, obstacle=0.0, pace=(self.method != "ours_nopace"))
            if not s["committed"] and d <= m.d_safe + ARRIVE:
                v = 0.0
                s["wait"] += 0.25
                if s["wait"] > m.wait_timeout_s:
                    s["timeout"] = True
                    self.commit(self.fusion.default(), t, d)
        if s["committed"]:
            v = m.v_cruise
        if v == 0.0 and not s["stopped_prev"]:
            s["stops"] += 1
        s["stopped_prev"] = v == 0.0
        s["post"] = [round(float(x), 3) for x in np.atleast_1d(post)]
        self.v_lim = v
        self.trace.append([round(self.now() - self.t_route0, 2), self.k, round(self.pose[0], 2), round(self.pose[1], 2),
                           round(self.pose[2], 2), round(d, 2), round(v, 2), round(self._last_cmd[0], 2),
                           round(self._last_cmd[1], 2), round(max(s["post"]), 3), int(s["mi_on"]),
                           *[round(vis.get(b, 0.0), 2) for b in "LSR"]])
        self.status(d, p)

    def commit(self, b: str, t: float, d: float):
        s, j = self.st, self.J()
        s.update(committed=True, choice=b, t_commit=t, d_commit=d,
                 vision_at_commit={k: round(v, 3) for k, v in self.vision_now().items()})
        self.get_logger().info(f"junction {self.k}: committed {b} ({'right' if b == j['target'] else 'WRONG'},"
                               f" wanted {j['target']}) {d:.1f} m before the centre after {t:.1f} s")
        if self.method != "arm_models":                  # (the arm's commands are logged by arm_controller_node)
            post = self.st["post"] if s["timeout"] else np.atleast_1d(self.fusion.posterior())
            self.write_log(dict(kind="command", prompt=None, result="ISSUED", confidence=round(float(max(post)), 3),
                                command={"L": "TURN LEFT", "R": "TURN RIGHT", "S": "GO STRAIGHT"}[b],
                                imagined={"L": "left hand", "R": "right hand", "S": "nothing"}[b],
                                wanted={"L": "left hand", "R": "right hand", "S": "nothing"}[j["target"]], dist=round(d, 1),
                                reason="waited 12 s, took the most likely way" if s["timeout"] else "evidence threshold reached",
                                votes=None, p5=None, ms=None, camera={k: round(v, 2) for k, v in self.vision_now().items()}))
        self.plan_exit(b)

    def plan_exit(self, b: str):
        """Path after the decision: through the junction centre into branch b."""
        j = self.J()
        c = np.array(j["centre"], float)
        h_out = (j["heading"] + {"S": 0, "L": 1, "R": -1}[b]) % 4
        u = np.array(STEP[h_out])
        if b == j["target"]:
            nxt = self.route["junctions"][self.k + 1]["centre"] if self.k + 1 < len(self.route["junctions"]) else self.route["finish"]
            end = np.array(nxt, float)
        else:
            depth = STUB_PROBE if b in j["branches"] else 0.25      # a branch that only vision "saw"
            end = c + u * depth
        self.exit_seg = (c, end)
        self.exit_branch = b
        turning = b != "S"
        self.phase = "to_centre" if turning else "out"
        if not turning:
            self.seg = self.exit_seg

    def status(self, d, p):
        j = self.J()
        self.publish_status({
            "state": "driving" if self.v_lim else "waiting at the junction", "v": round(self._last_cmd[0], 2),
            "junction": self.k, "junctions": len(self.route["junctions"]), "phase": self.phase,
            "dist": round(d, 2), "v_lim": round(self.v_lim, 2), "p_eeg": [round(float(x), 3) for x in p],
            "branches": self.fusion.branches if j else [], "posterior": self.st["post"],
            "committed": self.st["choice"], "target": j["target"] if j else None, "intent": self.intent,
            "obstacle": round(self.obstacle, 2),
            "vision": {k: round(v, 2) for k, v in self.vision_now().items()} if j else {}})

    # ------------------------------------------------------------------ driving (20 Hz)
    def drive(self):
        if self.pose is None or self.k < 0 or self.done or not self.signal_ok():
            return
        x, y, yaw = self.pose
        pos = np.array([x, y])
        A, B = self.seg
        L = float(np.linalg.norm(B - A))
        u = (B - A) / max(L, 1e-9)
        s_along = float((pos - A) @ u)
        v_cap = self.v_lim if self.phase == "approach" else self.m.v_cruise
        rem = L - s_along

        # phase transitions
        if self.phase == "approach":
            pass
        elif self.phase == "to_centre":
            v_cap = min(v_cap, math.sqrt(0.2 ** 2 + 2 * 0.8 * max(rem, 0)))
            if rem < 0.15:
                self.phase, self.seg, self.mode = "out", self.exit_seg, "rotate"
                return self.drive()
        elif self.phase == "out":
            j = self.J()
            if self.exit_branch == j["target"]:
                if s_along >= 0.5:
                    return self.finish_junction()
            else:
                v_cap = min(v_cap, math.sqrt(0.05 + 2 * 0.8 * max(rem, 0)))
                if rem < 0.1 or self.front_clear < 0.35:
                    # wrong branch: the user notices, the chair goes back to the junction
                    self.st["recovered"] = True
                    self.get_logger().info(f"junction {self.k}: wrong branch {self.exit_branch}, turning back")
                    self.note("wrong way: turning back to the junction")
                    self.phase, self.mode = "back", "rotate"
                    self.seg = (pos.copy(), np.array(j["centre"], float))
                    return
        elif self.phase == "back":
            v_cap = min(v_cap, math.sqrt(0.04 + 2 * 0.8 * max(rem, 0)))
            if rem < 0.15:
                self.plan_exit(self.J()["target"])
                if self.phase == "to_centre":
                    self.phase = "out"
                self.seg, self.mode = self.exit_seg, "rotate"
                return
        elif self.phase == "finish":
            v_cap = min(v_cap, math.sqrt(2 * 0.6 * max(rem - 0.3, 0)))
            if rem < 0.4:
                return self.finish_route()

        # pure pursuit along the segment, rotate on the spot for big heading changes
        # (while still undecided the chair may roll past the centre: keep heading straight on)
        reach = max(s_along, 0) + LOOK
        look = A + u * (reach if self.phase == "approach" else min(reach, L))
        ang = wrap(math.atan2(look[1] - y, look[0] - x) - yaw)
        seg_ang = wrap(math.atan2(u[1], u[0]) - yaw)
        if self.mode == "rotate" or abs(seg_ang) > 1.0:
            self.mode = "rotate" if abs(seg_ang) > 0.12 else "track"
        tw = Twist()
        if self.mode == "rotate":
            tw.angular.z = float(np.clip(2.0 * seg_ang, -1.0, 1.0))
        else:
            tw.angular.z = float(np.clip(2.2 * ang, -1.2, 1.2))
            obst = max(self.obstacle, self.vis_obstacle if self.vision_src == "segformer" and self.phase == "approach" else 0.0)
            v = v_cap * max(0.0, math.cos(ang)) * (1.0 - 0.6 * obst)
            safety = self.front_clear < 0.25 + 0.4 * v
            if safety and not self._safety_prev:
                self.safety_stops += 1
            self._safety_prev = safety
            tw.linear.x = 0.0 if safety else float(v)
        self._last_cmd = (tw.linear.x, tw.angular.z)
        self.cmd_pub.publish(tw)

    def finish_junction(self):
        j, s = self.J(), self.st
        t = self.now() - self.t_j0
        correct = s["choice"] == j["target"] and not s["recovered"]
        self.results.append(dict(
            junction=self.k, branches="".join(j["branches"]), target=j["target"], choice=s["choice"],
            correct=bool(correct), recovered=bool(s["recovered"]), time=round(t, 2), stops=s["stops"],
            wait=round(s["wait"], 2), timeout=s["timeout"],
            decided_before_m=None if s["d_commit"] is None else round(s["d_commit"], 2),
            dist_m=j["dist_m"], min_clearance_m=round(s["min_clear"], 3),
            vision_script=j["vision"], vision_at_commit=s.get("vision_at_commit")))
        self.get_logger().info(f"junction {self.k} done: {'correct' if correct else 'wrong'} in {t:.1f} s, "
                               f"{s['stops']} stop(s)")
        self.set_intent("rest")
        self.start_junction(self.k + 1, j["centre"])

    def finish_route(self):
        self.done = True
        self.cmd_pub.publish(Twist())
        R = self.results
        total = self.now() - self.t_route0
        self.note("arrived")
        self.publish_status({"state": "arrived", "junction": self.k, "junctions": len(R), "phase": "done", "v": 0.0, "v_lim": 0.0})
        summary = dict(
            subject=self.subject, method=self.method, vision=self.vision_src, vision_frames=self.vis_frames, paths_rule=self.paths_rule, doors=self.doors,
            route_seed=self.route["route_seed"], route=self.route,
            decoder_acc_lr=self.dec_acc,
            fusion=dict(evidence_scale=self.f.evidence_scale, hazard=self.f.hazard, commit_p=self.f.commit_p),
            junction_acc=float(np.mean([r["correct"] for r in R])), success=all(r["correct"] for r in R),
            time=round(total, 2), stops=int(sum(r["stops"] for r in R)), wrong_branches_driven=int(sum(r["recovered"] for r in R)),
            safety_stops=self.safety_stops, signal_stops=self.signal_stops, min_clearance_m=round(self.min_clear, 3),
            length_m=round(sum(j["dist_m"] for j in self.route["junctions"]), 1),
            obstacles=len(self.route.get("obstacles", [])), junctions=R,
            model=getattr(self, "model", "mvp"), commands=self.cmd_log,
            trace_cols=["t", "junction", "x", "y", "yaw", "dist", "v_lim", "v_cmd", "w_cmd", "p_max", "imagining",
                        "vision_L", "vision_S", "vision_R"],
            trace=self.trace)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tag = "" if self.vision_src == "script" else f"_{self.vision_src}"
        f = self.out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{self.subject}_{self.method}{tag}_route{self.route['route_seed']}.json"
        f.write_text(json.dumps(summary, indent=1))
        self.get_logger().info(
            f"ROUTE DONE {self.method} {self.subject}: {sum(r['correct'] for r in R)}/{len(R)} correct, "
            f"{total:.0f} s, {summary['stops']} stops, min clearance {self.min_clear:.2f} m -> {f}")
        if self.shutdown_on_finish:
            raise SystemExit(0)


def spin(cls):
    rclpy.init()
    node = cls()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    spin(Controller)
