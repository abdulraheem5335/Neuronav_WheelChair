"""The user's brain, replayed: real decoder outputs of one person, every 0.25 s.

Uses the MVP's VirtualUser on its exported streams (held-out day-2 recordings): while the
user just rides along it plays real rest periods; when the user decides to turn it plays a
real left- or right-hand imagery trial (continuing with further trials while they keep
imagining). Swapping this node for a live decoder only requires publishing the same topic.

Subscribes  /wheelchair/user_intent  std_msgs/String             rest | left | right
Publishes   /wheelchair/eeg_probs    std_msgs/Float32MultiArray  [p_left, p_right, p_rest]
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from neuronav_wheelchair.mvp_bridge import load_user, use_mvp


class BciReplay(Node):
    def __init__(self):
        super().__init__("bci_replay")
        p = self.declare_parameter
        root = use_mvp(p("mvp_root", "").value)
        from neuronav.sim import VirtualUser   # noqa: E402  (MVP code)
        subject = p("subject", "A03").value
        key = p("stream", "calT").value          # calT = calibrated on day 1 (MVP default)
        seed = int(p("seed", 0).value)
        streams, _, meta, _ = load_user(root, subject)
        self.user = VirtualUser(streams, key, np.random.default_rng(seed))
        self.intent = "rest"
        self.pub = self.create_publisher(Float32MultiArray, "/wheelchair/eeg_probs", 10)
        self.create_subscription(String, "/wheelchair/user_intent", self.on_intent, 10)
        self.create_timer(0.25, self.tick)
        acc = meta.get("test_calibrated", {}).get("acc_lr")
        self.get_logger().info(f"replaying {subject} ({key}), decoder left/right accuracy {acc}")

    def on_intent(self, msg: String):
        it = msg.data.strip()
        if it == self.intent:
            return
        self.intent = it
        if it == "left":
            self.user.start_mi(0)
        elif it == "right":
            self.user.start_mi(1)
        else:
            self.user.stop_mi()

    def tick(self):
        p = np.asarray(self.user.next(), float)
        self.pub.publish(Float32MultiArray(data=[float(x) for x in p]))


def main():
    rclpy.init()
    node = BciReplay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
