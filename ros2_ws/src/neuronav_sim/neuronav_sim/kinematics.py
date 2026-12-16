"""Servo angles <-> joint values <-> tip position for the Neuronav arm model.

Servo convention (same as the ESP32 firmware): base 20-160 deg (90 = straight ahead,
"right" increases), lift 30-150 deg (90 = horizontal, "up" increases), gripper 10-100 deg.
URDF joints use axes chosen so that joint value = (servo - neutral) in radians.
"""
from __future__ import annotations

import math

# geometry (metres) — keep in sync with urdf/neuronav_arm.urdf
SHOULDER_Z = 0.245      # lift joint height above the ground
TIP_LENGTH = 0.215      # lift joint -> tool tip

NEUTRAL = {"base": 90, "lift": 90, "grip": 10}


def servo_to_joint(name: str, servo_deg: float) -> float:
    return math.radians(servo_deg - NEUTRAL[name])


def joint_to_servo(name: str, rad: float) -> int:
    return int(round(math.degrees(rad) + NEUTRAL[name]))


def tip_position(base_deg: float, lift_deg: float) -> tuple[float, float, float]:
    """World position of the tool tip for given servo angles (robot base at the origin, facing +x)."""
    yaw = -math.radians(base_deg - 90)       # "right" (larger angle) turns clockwise seen from above
    elev = math.radians(lift_deg - 90)       # "up" (larger angle) raises the tip
    r = TIP_LENGTH * math.cos(elev)
    return (r * math.cos(yaw), r * math.sin(yaw), SHOULDER_Z + TIP_LENGTH * math.sin(elev))
