"""Import the MVP's code (<mvp>/neuronav) and load one user's recorded decoder outputs.

This package lives in <mvp>/gazebo/ and uses the MVP's modules as they are: this module only
puts the MVP folder on sys.path. Nothing here needs torch:
the simulation replays the decoder outputs the MVP exported (streams.npz), exactly as its
2-D benchmark does, so results are directly comparable.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def find_mvp(hint: str = "") -> Path:
    cands = [hint, os.environ.get("NEURONAV_MVP", "")]
    here = Path(__file__).resolve()
    for p in here.parents:                                    # this package lives in <mvp>/gazebo/...
        cands += [str(p), str(p / "mvp")]
    for c in cands:
        if c and (Path(c) / "neuronav" / "fusion.py").is_file():
            return Path(c).resolve()
    raise FileNotFoundError("MVP code not found: pass mvp_root:=/path/to/mvp or set NEURONAV_MVP")


def use_mvp(hint: str = "") -> Path:
    root = find_mvp(hint)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def load_user(root: Path, subject: str):
    """streams (dict of arrays), class prior (3,), meta, chosen fusion settings or None."""
    import numpy as np
    d = root / "outputs" / "decoders" / subject
    if not (d / "streams.npz").is_file():
        raise FileNotFoundError(f"no decoder outputs for {subject} in {d} (run the MVP's train script)")
    streams = dict(np.load(d / "streams.npz", allow_pickle=True))   # the MVP's own export
    meta = json.loads((d / "meta.json").read_text())
    chosen = None
    for tag in ("bnci", "mmidb"):
        f = root / "outputs" / "benchmark" / f"chosen_{tag}.json"
        if f.is_file():
            chosen = json.loads(f.read_text()).get(subject, chosen)
    return streams, np.array(meta["class_prior"], float), meta, chosen
