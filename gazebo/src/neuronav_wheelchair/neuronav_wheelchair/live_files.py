"""The running simulation, as small files the MVP dashboard reads (<mvp>/outputs/gazebo/live/).

  status.json     what the chair is doing (4 Hz)      camera.jpg   what SegFormer sees
  commands.jsonl  one line per prompt / event         eeg.jpg      EEG and the models' votes
Files are replaced in one step, so the dashboard never reads half a file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def live_dir(root: Path) -> Path:
    d = Path(root) / "outputs" / "gazebo" / "live"
    d.mkdir(parents=True, exist_ok=True)
    return d


def put(path: Path, data: bytes):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def put_json(path: Path, obj):
    put(path, json.dumps(obj).encode())


def put_image(path: Path, bgr, cv2, quality: int = 80):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        put(path, buf.tobytes())
