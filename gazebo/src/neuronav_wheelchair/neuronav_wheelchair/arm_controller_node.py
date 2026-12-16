"""The wheelchair driven by four imagined commands, decoded by the robotic arm's models.

  feet = GO / GO STRAIGHT     left hand = TURN LEFT     right hand = TURN RIGHT     tongue = STOP

The chair never moves without a command. It starts parked and prompts the user until GO is issued. Every
command carries it as far as the next junction: there it prompts again, slows down as the junction comes
closer, and waits 0.6 m before it for as long as no command is sure enough (it never guesses). STOP parks it
until GO. While it prompts, the camera (SegFormer) says which turns exist. Laser stop, signal-loss stop and the
driving itself are those of controller_node.

Every prompt ends in one line of the command log: what each model heard, the command, issued or withheld, why.

Publishes   /wheelchair/prompt  String JSON {"id"}      /wheelchair/command_log  String JSON, one per line
Subscribes  /wheelchair/eeg_signal, /wheelchair/arm_votes   (arm_eeg_node)   + controller_node's sensor topics
"""
from __future__ import annotations

import json
import math

import numpy as np
from std_msgs.msg import Float32, String

from neuronav_wheelchair.controller_node import ARRIVE, Controller, spin

WANT = {"L": "left", "R": "right", "S": "feet"}
BRANCH = {"left": "L", "right": "R", "feet": "S"}
NEAR = 3.0                # m: from here on the camera can rule a side path out
PAUSE = 0.5               # s between two prompts
VOTE_TIMEOUT = 8.0        # s: prompt again if no vote arrived
PLANNED_STOP = 1          # the simulated user asks for one STOP per route, at this junction


class ArmController(Controller):
    ready = False

    def __init__(self):
        super().__init__()
        from arm_models.commands import IMAGINED, CommandGate          # noqa: E402  (mvp on the path by now)
        self.gate, self.IMAGINED = CommandGate(), IMAGINED
        self.method = "arm_models"
        self.model = self.declare_parameter("model", "all").value
        self.parked = True
        self.prompt, self.prompt_id, self.t_next = None, 0, 0.0
        self.frac, self.last_vote = 0.0, None
        self.rests = 1                    # prompts the user lets pass before the next GO (shows that nothing happens)
        self.stop_planned = True
        self.best = {}
        self.prompt_pub = self.create_publisher(String, "/wheelchair/prompt", 10)
        self.create_subscription(Float32, "/wheelchair/eeg_signal", self.on_signal, 10)
        self.create_subscription(String, "/wheelchair/arm_votes", self.on_votes, 10)
        self.create_timer(0.25, self.tick)
        self.ready = True

    # ---------------------------------------------------------------- inputs
    def on_eeg(self, msg):
        """The MVP's 3-class output is not used here."""

    def on_signal(self, msg: Float32):
        self.last_rx["EEG"] = self.now()
        self.frac = float(msg.data)

    def vision_now(self) -> dict:
        """Side paths leave the picture when the chair is close: keep the best view of this approach."""
        v = super().vision_now()
        return {b: max(v.get(b, 0.0), self.best.get(b, 0.0)) if b in "LR" else v.get(b, 0.0) for b in "LSR"}

    def on_vision(self, msg: String):
        super().on_vision(msg)
        if self.ready and self.phase == "approach" and self.J() and self.dist_to_junction() < self.m.perception_range:
            for b, i in (("L", 0), ("R", 2)):
                self.best[b] = max(self.best.get(b, 0.0), float(self.vis_ema[i]))

    def start_junction(self, k, from_pt):
        self.best = {}
        super().start_junction(k, from_pt)
        if self.ready:
            self.gate.reset()
        if self.parked:
            self.v_lim = 0.0

    # ---------------------------------------------------------------- what the simulated user wants
    def wish(self) -> str:
        if self.parked:
            return "rest" if self.rests > 0 else "feet"
        if self.stop_planned and self.k == PLANNED_STOP:
            return "tongue"
        return WANT[self.J()["target"]]

    # ---------------------------------------------------------------- 4 Hz
    def listening(self) -> bool:
        """Does the chair need an answer now?"""
        return (self.phase == "approach" and self.J() is not None and not self.st["committed"]
                and (self.parked or self.dist_to_junction() <= self.m.perception_range))

    def tick(self):
        if self.pose is None or "EEG" not in self.last_rx:
            return
        if self.k < 0 and not self.done:
            if self.missing_inputs():
                return
            self.t_route0 = self.now()
            self.start_junction(0, self.route["start"])
            self.note("ready: the chair is parked and waits for GO")
        if self.done:
            return self.status(None, None)
        t = self.now()
        if not self.lost and self.listening():
            s, d = self.st, self.dist_to_junction()
            if s["seen_t"] is None and d <= self.m.perception_range:
                s["seen_t"] = t - self.t_j0
            if self.prompt and t - self.prompt["t"] > VOTE_TIMEOUT:
                self.prompt = None
            if self.prompt is None and t >= self.t_next:
                self.prompt_id += 1
                wish = self.wish()
                self.set_intent(wish)
                self.prompt = dict(id=self.prompt_id, t=t, wish=wish, parked=self.parked, k=self.k)
                self.prompt_pub.publish(String(data=json.dumps({"id": self.prompt_id})))
            # a clearer camera view can settle it after the votes are in
            if self.gate.n and not self.parked:
                r = self.gate.decide("junction", self.vision_now(), d <= NEAR)
                if r["issued"]:
                    self.issue(r, None, "clearer camera view: ")
        self.pace()
        self.trace_row()
        self.status(None, None)

    def pace(self):
        if self.phase != "approach" or self.J() is None:
            return
        m, s, d = self.m, self.st, self.dist_to_junction()
        if self.parked:
            v = 0.0
        elif s["committed"]:
            v = m.v_cruise
        elif d > m.perception_range:
            v = m.v_cruise
        else:                             # undecided: the MVP's rule, the less sure the slower; stop before the junction
            p = self.gate.posterior("junction", self.vision_now(), d <= NEAR) if self.gate.n else np.ones(5) / 5
            v = min(self.speed_fn(np.array([p.max(), 1 - p.max()]), False, d, obstacle=0.0, pace=True),
                    math.sqrt(2 * m.a_brake * max(d - m.d_safe, 0)))
            if d <= m.d_safe + ARRIVE:
                v = 0.0
                s["wait"] += 0.25
        if v == 0.0 and not s["stopped_prev"]:
            s["stops"] += 1
        s["stopped_prev"] = v == 0.0
        self.v_lim = v

    # ---------------------------------------------------------------- votes -> command
    def on_votes(self, msg: String):
        v = json.loads(msg.data)
        if not self.prompt or v["id"] != self.prompt["id"]:
            return
        q, self.prompt, self.t_next = self.prompt, None, self.now() + PAUSE
        self.last_vote = {**v, "wish": q["wish"]}
        if self.parked and q["wish"] == "rest":
            self.rests -= 1
        self.set_intent("rest")
        if not self.listening() or q["parked"] != self.parked or q["k"] != self.k:
            return                         # the decision was already taken during this prompt
        self.gate.add(np.asarray(v["p5"]))
        state = "parked" if self.parked else "junction"
        r = self.gate.decide(state, self.vision_now(), self.dist_to_junction() <= NEAR)
        if r["issued"]:
            self.issue(r, self.last_vote)
        else:
            self.log_command(r, self.last_vote)

    def issue(self, r: dict, vote, why: str = ""):
        wish = vote["wish"] if vote else self.wish()
        self.log_command({**r, "reason": why + r["reason"]}, vote, wish)
        cmd = r["command"]
        if cmd == "GO":
            self.parked, self.rests = False, 0
            self.gate.reset()
        elif cmd == "STOP":
            self.rests = 1 if wish == "tongue" else 0
            if wish == "tongue":
                self.stop_planned = False
            self.parked = True
            self.gate.reset()
        else:
            self.commit(BRANCH[r["heard"]], self.now() - self.t_j0, self.dist_to_junction())
            self.v_lim = self.m.v_cruise

    def log_command(self, r, vote, wish=None):
        self.write_log(dict(
            kind="command", prompt=vote["id"] if vote else self.prompt_id, command=r["command"],
            result="ISSUED" if r["issued"] else "WITHHELD", reason=r["reason"], imagined=self.IMAGINED[r["heard"]],
            confidence=r["p"], wanted=self.IMAGINED[wish or vote["wish"]], dist=round(self.dist_to_junction(), 1),
            votes=vote["votes"] if vote else None, p5=vote["p5"] if vote else None, ms=vote["ms"] if vote else None,
            camera={k: round(v, 2) for k, v in self.vision_now().items()}))

    # ---------------------------------------------------------------- records
    def trace_row(self):
        j = self.J()
        vis = self.vision_now() if j else {}
        self.trace.append([round(self.now() - self.t_route0, 2), self.k, *[round(x, 2) for x in self.pose],
                           round(self.dist_to_junction(), 2) if j else None, round(self.v_lim, 2),
                           round(self._last_cmd[0], 2), round(self._last_cmd[1], 2),
                           self.last_vote and round(max(self.last_vote["p5"]), 3), int(self.intent != "rest"),
                           *[round(vis.get(b, 0.0), 2) for b in "LSR"]])

    def status(self, d, p):
        j = self.J()
        self.publish_status({
            "state": self.state_text(), "prompt": self.prompt and self.prompt["id"], "prompt_progress": round(self.frac, 2),
            "junction": self.k, "junctions": len(self.route["junctions"]), "phase": self.phase,
            "dist": round(self.dist_to_junction(), 2) if j else None, "v": round(self._last_cmd[0], 2),
            "v_lim": round(self.v_lim, 2), "target": j["target"] if j else None, "intent": self.intent,
            "committed": self.st["choice"] if j else None, "obstacle": round(self.obstacle, 2),
            "vision": {k: round(v, 2) for k, v in self.vision_now().items()} if j else {}})

    def state_text(self):
        if self.done:
            return "arrived"
        if self.lost:
            return "stopped: signal lost"
        if self.phase == "approach" and self.J():
            if self.parked:
                return "parked, waiting for GO"
            if self.listening():
                return "waiting at the junction" if self.v_lim == 0 else "junction ahead, asking"
            return "driving"
        return {"back": "wrong way, turning back", "finish": "driving to the goal"}.get(self.phase, "carrying out the command")


def main():
    spin(ArmController)


if __name__ == "__main__":
    main()
