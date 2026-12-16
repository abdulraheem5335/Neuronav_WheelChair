"""One simulated approach to a junction with the MVP's own code. Called by the website's /api/junction.

  python junction.py '{"user":"A03","branches":["L","S"],"target":"L","vision":{"L":0.8,"S":0.8},"seed":0}'
"""
import json
import sys
from pathlib import Path

import numpy as np

MVP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MVP))
from neuronav.config import CFG, OUT  # noqa: E402
from neuronav.sim import Junction, VirtualUser, run_junction  # noqa: E402

q = json.loads(sys.argv[1])
u = q["user"]
d = OUT / "decoders" / u
streams = dict(np.load(d / "streams.npz", allow_pickle=True))
prior = np.array(json.loads((d / "meta.json").read_text())["class_prior"])
chosen = json.loads((OUT / "benchmark" / f"chosen_{'bnci' if u[0] == 'A' else 'mmidb'}.json").read_text()).get(u)
if chosen:
    CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = chosen
j = Junction(15.0, tuple(q["branches"]), q["vision"], q["target"])
out = []
for m in ("vanacker", "stop_decide", "ours"):
    r = run_junction(m, j, VirtualUser(streams, "calT", np.random.default_rng(q["seed"])), prior, np.random.default_rng(q["seed"]))
    out.append(dict(method=m, choice=r["choice"], correct=bool(r["correct"]), time=round(float(r["time"]), 2), stops=int(r["stops"]),
                    wait=float(r["wait"]), trace=[[round(float(x), 3) for x in t[:4]] for t in r["trace"]]))
print(json.dumps(out))
