"""Generate the Gazebo world, the wheelchair model and the route file for one benchmark route.

Route r is the MVP benchmark's route r: make_route(np.random.default_rng(1000 + r)), so the
same junctions, vision readings and user intentions as mvp/scripts/benchmark.py.

  ros2 run neuronav_wheelchair make_world --route 3 --out /tmp/ward
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuronav_wheelchair import layout, model, textures
from neuronav_wheelchair.mvp_bridge import use_mvp


def generate(route: int, out: Path, mvp_root: str = "", obstacles: bool = False, camera: bool = False,
             laser: bool = True, rtf: float = 1.0, realistic: bool = True, doors: str = "open") -> dict:
    import numpy as np
    use_mvp(mvp_root)
    from neuronav.sim import make_route          # noqa: E402  (MVP code)
    lay = layout.build(make_route(np.random.default_rng(1000 + route)), seed=route, obstacles=obstacles)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"world": out / f"ward_route{route}.sdf", "chair": out / "wheelchair.sdf",
             "route": out / f"route{route}.json"}
    tex = textures.ensure(out / "textures") if realistic else None
    paths["world"].write_text(layout.world_sdf(lay, sensors=laser or camera, rtf=rtf, textures=tex, doors=doors))
    paths["chair"].write_text(model.wheelchair_sdf(camera=camera, laser=laser))
    paths["route"].write_text(json.dumps(layout.to_json(lay), indent=1))
    return {k: str(v) for k, v in paths.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", type=int, default=1)
    ap.add_argument("--out", default="/tmp/neuronav_ward")
    ap.add_argument("--mvp-root", default="")
    ap.add_argument("--obstacles", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--doors", choices=("open", "mixed"), default="open")
    a = ap.parse_args()
    print(json.dumps(generate(a.route, Path(a.out), a.mvp_root, a.obstacles, a.camera, doors=a.doors), indent=1))


if __name__ == "__main__":
    main()
