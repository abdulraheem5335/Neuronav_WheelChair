"""Simulated ESP32: the same command semantics and safety rules as firmware/neuronav_arm, but
driving the Gazebo model instead of real servos.

Subscribes  /neuronav/command      std_msgs/String   left|right|up|down|home|stop|estop|rearm|hb|grasp|release
Publishes   /neuronav/arm_status   std_msgs/String   "pos:<base>,<lift>,<grip>,<OK|ESTOP|STALE>" (10 Hz + on command)
            /neuronav/sim/{base,lift,grip}_cmd  std_msgs/Float64  joint targets (rad), bridged to Gazebo

Rules mirrored from the firmware: joint limits, 3-degree steps per command, smooth 1-degree micro-steps
every 15 ms, 1 s heartbeat watchdog (silence = hold), latching E-STOP until "rearm".
"""
from __future__ import annotations

import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

from neuronav_sim.kinematics import servo_to_joint


class Joint:
    def __init__(self, name: str, pos: int, lo: int, hi: int):
        self.name, self.pos, self.target, self.lo, self.hi = name, pos, pos, lo, hi

    def set_target(self, t: int) -> None:
        self.target = max(self.lo, min(self.hi, t))

    def step(self) -> bool:
        if self.pos == self.target:
            return False
        self.pos += 1 if self.target > self.pos else -1
        return True


class ArmSimNode(Node):
    def __init__(self):
        super().__init__("neuronav_arm_sim")
        p = self.declare_parameter
        self.step_deg = p("step_deg", 3).value
        self.watchdog_s = p("watchdog_ms", 1000).value / 1000.0
        self.joints = {
            "base": Joint("base", 90, p("base_min", 20).value, p("base_max", 160).value),
            "lift": Joint("lift", 90, p("lift_min", 30).value, p("lift_max", 150).value),
            "grip": Joint("grip", 10, 10, 100),
        }
        self.estopped = False
        self.last_heard = 0.0
        self.cmd_pub = {k: self.create_publisher(Float64, f"/neuronav/sim/{k}_cmd", 10) for k in self.joints}
        self.status_pub = self.create_publisher(String, "/neuronav/arm_status", 10)
        self.create_subscription(String, "/neuronav/command", self.on_command, 10)
        self.create_timer(p("step_ms", 15).value / 1000.0, self.on_step)
        self.create_timer(0.1, self.publish_status)
        self.publish_joints()
        self.get_logger().info("Neuronav simulated arm ready (watchdog %.1f s)" % self.watchdog_s)

    # --- firmware semantics -------------------------------------------------------------
    def alive(self) -> bool:
        return time.monotonic() - self.last_heard < self.watchdog_s

    def hold(self) -> None:
        for j in self.joints.values():
            j.target = j.pos

    def on_command(self, msg: String) -> None:
        cmd = msg.data.strip()
        self.last_heard = time.monotonic()
        b, a, g = self.joints["base"], self.joints["lift"], self.joints["grip"]
        if cmd == "estop":
            self.estopped = True
            self.hold()
        elif cmd == "rearm":
            self.estopped = False
            self.hold()
        elif cmd == "stop":
            self.hold()
        elif cmd == "hb" or self.estopped:
            pass
        elif cmd == "left":
            b.set_target(b.target - self.step_deg)
        elif cmd == "right":
            b.set_target(b.target + self.step_deg)
        elif cmd == "up":
            a.set_target(a.target + self.step_deg)
        elif cmd == "down":
            a.set_target(a.target - self.step_deg)
        elif cmd == "grasp":
            g.set_target(100)
        elif cmd == "release":
            g.set_target(10)
        elif cmd == "home":
            b.set_target(90)
            a.set_target(90)
            g.set_target(10)
        else:
            self.get_logger().warn(f"unknown command '{cmd}'")
        self.publish_status()

    def on_step(self) -> None:
        if self.estopped or not self.alive():
            self.hold()
        moved = [j.step() for j in self.joints.values()]
        if any(moved):
            self.publish_joints()

    # --- outputs --------------------------------------------------------------------------
    def publish_joints(self) -> None:
        for k, j in self.joints.items():
            self.cmd_pub[k].publish(Float64(data=servo_to_joint(k, j.pos)))

    def publish_status(self) -> None:
        state = "ESTOP" if self.estopped else ("OK" if self.alive() else "STALE")
        j = self.joints
        self.status_pub.publish(String(data=f"pos:{j['base'].pos},{j['lift'].pos},{j['grip'].pos},{state}"))


def main() -> None:
    rclpy.init()
    node = ArmSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
