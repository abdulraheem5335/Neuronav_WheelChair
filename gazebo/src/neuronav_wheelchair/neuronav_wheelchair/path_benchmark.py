"""Old rule (doors = paths) against the new one (free space + floor) on the same pictures with known answers.

  python3 -m neuronav_wheelchair.path_benchmark capture --route 1 --doors mixed --out DIR     needs ROS, starts Gazebo
  <venv python> -m neuronav_wheelchair.path_benchmark score --out DIR                         needs torch, no ROS

capture puts the chair 7 to 1.5 m before every junction (slightly off centre and turned, as when driving) and saves
colour and depth. score runs SegFormer once per picture and both rules on it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

DISTS = (7.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5)
HEAD = [0.0, math.pi / 2, math.pi, -math.pi / 2]


def capture(a):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from ros_gz_interfaces.msg import Entity
    from ros_gz_interfaces.srv import SetEntityPose
    from sensor_msgs.msg import Image

    from neuronav_wheelchair.make_world import generate
    a.out.mkdir(parents=True, exist_ok=True)
    files = generate(a.route, a.out / "world", a.mvp_root, obstacles=True, camera=True, doors=a.doors)
    route = json.loads(Path(files["route"]).read_text())
    run = lambda cmd: subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: E731
    T = "/wheelchair/camera/{}@sensor_msgs/msg/Image[gz.msgs.Image"
    procs = [run(["gz", "sim", "-r", "-s", "--headless-rendering", files["world"]])]
    try:
        time.sleep(6)
        subprocess.run(["ros2", "run", "ros_gz_sim", "create", "-name", "wheelchair", "-file", files["chair"], "-z", "0.02"],
                       check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(run(["ros2", "run", "ros_gz_bridge", "parameter_bridge", T.format("image"), T.format("depth_image"),
                          "/world/neuronav_ward/set_pose@ros_gz_interfaces/srv/SetEntityPose"]))
        rclpy.init()
        n = rclpy.create_node("path_capture")
        got = {}
        for k in ("image", "depth_image"):
            n.create_subscription(Image, f"/wheelchair/camera/{k}", lambda m, k=k: got.__setitem__(k, m), qos_profile_sensor_data)
        cli = n.create_client(SetEntityPose, "/world/neuronav_ward/set_pose")
        if not cli.wait_for_service(30):
            raise RuntimeError("Gazebo did not start")
        stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9          # noqa: E731

        def spin(cond, limit=20):
            t = time.time()
            while not cond():
                rclpy.spin_once(n, timeout_sec=0.1)
                if time.time() - t > limit:
                    raise RuntimeError("no picture from the camera")
        spin(lambda: len(got) == 2, 40)
        rng, k = np.random.default_rng(100 + a.route), 0
        for j in route["junctions"]:
            hx, hy = math.cos(HEAD[j["heading"]]), math.sin(HEAD[j["heading"]])
            for d in DISTS:
                if d > j["dist_m"] - 0.5:
                    continue
                off, yaw = rng.uniform(-0.12, 0.12), HEAD[j["heading"]] + math.radians(rng.uniform(-4, 4))
                r = SetEntityPose.Request(entity=Entity(name="wheelchair", type=Entity.MODEL))
                r.pose.position.x = j["centre"][0] - hx * d - hy * off
                r.pose.position.y = j["centre"][1] - hy * d + hx * off
                r.pose.position.z = 0.02
                r.pose.orientation.z, r.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                f = cli.call_async(r)
                spin(f.done)
                t0 = stamp(got["image"]) + 0.7                 # sim time: settled, and surely a new picture
                spin(lambda: stamp(got["image"]) >= t0 and stamp(got["image"]) == stamp(got["depth_image"]))
                im, de = got["image"], got["depth_image"]
                rgb = np.frombuffer(im.data, np.uint8).reshape(im.height, im.width, -1)[:, :, :3]
                dep = np.frombuffer(de.data, np.float32).reshape(de.height, de.width)
                np.savez_compressed(a.out / f"r{a.route}_{a.doors}_j{j['index']}_{d:.1f}.npz", rgb=rgb, depth=dep,
                                    d=d, truth=[b in j["branches"] for b in "LSR"], route=a.route, j=j["index"])
                k += 1
        print(f"route {a.route}, doors {a.doors}: {k} pictures")
    finally:
        for p in procs:
            os.killpg(p.pid, signal.SIGINT)
        time.sleep(3)
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def score(a):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from neuronav_wheelchair import path_finder
    from neuronav_wheelchair.mvp_bridge import use_mvp
    use_mvp(a.mvp_root)
    from neuronav.vision import FLOOR, Segmenter, analyze
    seg, rows, rng = None, [], np.random.default_rng(0)
    for f in sorted(a.out.glob("r*.npz")):
        z = np.load(f)
        lf = f.with_suffix(".seg.npy")
        if not lf.exists():
            seg = seg or Segmenter()
            np.save(lf, seg(z["rgb"][:, :, ::-1]))
        lab = np.load(lf)
        h, w = z["depth"].shape
        big = lab[(np.arange(h) * lab.shape[0] // h)[:, None], (np.arange(w) * lab.shape[1] // w)[None]]
        dep = path_finder.add_noise(z["depth"], rng)
        rows.append(dict(f=f.stem, route=int(z["route"]), doors=f.stem.split("_")[1], d=float(z["d"]), truth=z["truth"].tolist(),
                         old=analyze(lab).p.tolist(), new=path_finder.analyze(dep, np.isin(big, FLOOR)).p.tolist(),
                         depth_only=path_finder.analyze(dep).p.tolist()))
    (a.out / "scores.json").write_text(json.dumps(rows))
    report(rows)


def report(rows):
    """Found = real side paths reported; invented = side paths reported where there is a wall or a closed door."""
    for doors in sorted({r["doors"] for r in rows}):
        for m in ("old", "depth_only", "new"):
            print(f"\ndoors {doors}, {m}:  distance | side paths found | invented | straight right")
            for lo, hi in ((1, 2.2), (2.2, 3.5), (3.5, 5.5), (5.5, 8)):
                R = [r for r in rows if r["doors"] == doors and lo < r["d"] < hi]
                side = [(r["truth"][i], r[m][i] >= 0.5) for r in R for i in (0, 2)]
                y, no = [s for t, s in side if t], [s for t, s in side if not t]
                st = [r["truth"][1] == (r[m][1] >= 0.5) for r in R]
                print(f"   {lo:.1f}-{hi:.1f} m   {sum(y):3d}/{len(y):3d} = {np.mean(y or [0]):4.0%}   {sum(no):3d}/{len(no):3d} = "
                      f"{np.mean(no or [0]):4.0%}   {np.mean(st or [0]):4.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("capture", "score"))
    ap.add_argument("--route", type=int, default=0)
    ap.add_argument("--doors", choices=("open", "mixed"), default="mixed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mvp-root", default="")
    a = ap.parse_args()
    (capture if a.step == "capture" else score)(a)


if __name__ == "__main__":
    main()
