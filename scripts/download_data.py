"""Download the public data the MVP uses (run once).

    python scripts/download_data.py            # everything
    python scripts/download_data.py bnci video # only some parts

Parts:
  bnci      BCI Competition IV-2a (BNCI2014-001), 9 subjects x 2 sessions, ~780 MB
  eegmmidb  PhysioNet EEG Motor Movement/Imagery DB, imagery runs R04/R08/R12, 109 subjects, ~850 MB
  video     3 hospital-corridor clips from Pexels (free licence), ~8 MB
Files that already exist with the right size are skipped, so it is safe to re-run.
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
UA = {"User-Agent": "Mozilla/5.0 (fyp-eeg-wheelchair-mvp)"}


def fetch(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                total = int(r.headers.get("Content-Length") or 0)
                if dest.exists() and total and dest.stat().st_size == total:
                    print(f"  skip  {dest.name} (already {total/1e6:.1f} MB)")
                    return
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                if total and tmp.stat().st_size != total:
                    raise IOError(f"size mismatch {tmp.stat().st_size} != {total}")
                tmp.replace(dest)
                print(f"  ok    {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
                return
        except Exception as e:  # noqa: BLE001
            print(f"  retry {dest.name} ({attempt}/{retries}): {e}")
            time.sleep(3 * attempt)
    print(f"  FAILED {url}")


def bnci() -> None:
    print("BCI IV-2a (BNCI2014-001)")
    for s in range(1, 10):
        for sess in "TE":
            name = f"A{s:02d}{sess}.mat"
            fetch(f"https://bnci-horizon-2020.eu/database/data-sets/001-2014/{name}",
                  ROOT / "eeg" / "bnci2014_001" / name)


def eegmmidb() -> None:
    print("PhysioNet EEGMMIDB (imagery runs 4, 8, 12)")
    for s in range(1, 110):
        for run in (4, 8, 12):
            name = f"S{s:03d}R{run:02d}.edf"
            fetch(f"https://physionet.org/files/eegmmidb/1.0.0/S{s:03d}/{name}",
                  ROOT / "eeg" / "eegmmidb" / f"S{s:03d}" / name)


VIDEOS = {
    # Pexels id: (direct file, short description)
    "5203511": "https://videos.pexels.com/video-files/5203511/5203511-hd_1920_1080_30fps.mp4",
    "5203510": "https://videos.pexels.com/video-files/5203510/5203510-hd_1920_1080_30fps.mp4",
    "36718656": "https://videos.pexels.com/video-files/36718656/15562316_1920_1080_30fps.mp4",
}


def video() -> None:
    print("Hospital corridor clips (Pexels, free licence)")
    for vid, url in VIDEOS.items():
        fetch(url, ROOT / "video" / f"pexels_{vid}.mp4")


PARTS = {"bnci": bnci, "video": video, "eegmmidb": eegmmidb}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(PARTS)
    for p in wanted:
        PARTS[p]()
    print("done")
