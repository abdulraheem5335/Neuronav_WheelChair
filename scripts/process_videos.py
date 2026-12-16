"""Run the vision pipeline on the corridor clips once and cache the results in outputs/vision/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronav.config import DATA, OUT  # noqa: E402
from neuronav.vision import Segmenter, process_video  # noqa: E402

CLIPS = [("pexels_5203511", False), ("pexels_5203511", True),   # True = mirrored copy
         ("pexels_36718656", False), ("pexels_5203510", False)]

if __name__ == "__main__":
    seg = Segmenter()
    for name, mirror in CLIPS:
        tag = name + ("_mirror" if mirror else "")
        out = process_video(DATA / "video" / f"{name}.mp4", OUT / "vision" / f"{tag}.npz",
                            step=2, mirror=mirror, seg_model=seg)
        print("cached", out.name, flush=True)
