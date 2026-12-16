"""Step from training to the wheelchair: copy the trained weights into mvp/outputs/arm_models/.

  python scripts/install_weights.py <neuronav_paper_results>            compare only
  python scripts/install_weights.py <neuronav_paper_results> --write    copy, replacing the current weights

<neuronav_paper_results> is the folder notebook 05 writes (scripts/kaggle.sh output downloads it).
The first seed of each model is used, fixed in advance: no seed is picked by its test score.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

DEST = Path(__file__).resolve().parents[2] / "outputs" / "arm_models"
RUN = {m: f"atcnet_tvt__{m}__S{{s:02d}}__seed1" for m in ("EEGNet", "ShallowConvNet", "EEGTCNet", "ATCNet")}
RUN["TCFormer"] = "tcformer__TCFormer__S{s:02d}__seed0__aug"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    pairs = [(a.results / f"{run.format(s=s)}{ext}", DEST / m / f"A{s:02d}{ext}")
             for m, run in RUN.items() for s in range(1, 10) for ext in (".pt", ".npz")]
    missing = [src.name for src, _ in pairs if not src.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} files missing in {a.results}, e.g. {missing[0]}")
    changed = [(s, d) for s, d in pairs if not (d.exists() and filecmp.cmp(s, d, shallow=False))]
    print(f"{len(pairs) - len(changed)} of {len(pairs)} files already identical")
    if a.write:
        for s, d in changed:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
        print(f"copied {len(changed)} files to {DEST}")


if __name__ == "__main__":
    main()
