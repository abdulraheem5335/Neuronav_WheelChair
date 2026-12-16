"""Procedural textures for the hospital ward (written once as PNGs, no image library needed).

  floor.png    light vinyl tiles (0.6 m) with speckle and grout lines, one 2.4 m cell
  wall.png     painted wall, dark kick band, handrail line, one 2.4 m x 2.6 m panel
  ceiling.png  acoustic tiles with a light panel in the middle
  door.png     light wood door leaf with a vision window and a push plate
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

VERSION = 1   # bump when the look changes, to regenerate cached files


def _png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _noise(rng, h, w, amp):
    return rng.normal(0, amp, (h, w, 1))


def floor(rng, n=512):
    img = np.ones((n, n, 3)) * np.array([196, 196, 186])
    tile = n // 4
    for i in range(4):
        for j in range(4):
            img[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] += rng.normal(0, 5)      # tile-to-tile shade
    img += _noise(rng, n, n, 6)
    speck = rng.random((n, n)) < 0.02
    img[speck] -= 40
    for k in range(5):                                                                 # grout lines
        a = min(k * tile, n - 2)
        img[a:a + 2, :] = [150, 150, 142]
        img[:, a:a + 2] = [150, 150, 142]
    return img.clip(0, 255)


def wall(rng, w=512, h=555):
    """2.4 m wide x 2.6 m high; row 0 is the top of the wall."""
    img = np.ones((h, w, 3)) * np.array([226, 230, 224]) + _noise(rng, h, w, 2.5)
    m = h / 2.6                                                      # pixels per metre
    img[int(h - 0.15 * m):] = np.array([92, 104, 110]) + _noise(rng, h - int(h - 0.15 * m), w, 3)      # kick band
    y = int(h - 0.92 * m)
    img[y - 6:y + 6] = [182, 188, 186]                               # handrail
    img[y - 6:y - 3] = [208, 212, 210]
    img[int(h - 1.25 * m):int(h - 1.25 * m) + 3] = [120, 150, 160]    # thin colour line (wayfinding)
    return img.clip(0, 255)


def ceiling(rng, n=512):
    img = np.ones((n, n, 3)) * np.array([236, 236, 232]) + _noise(rng, n, n, 3)
    t = n // 4
    for k in range(5):
        a = min(k * t, n - 2)
        img[a:a + 2, :] = [200, 200, 196]
        img[:, a:a + 2] = [200, 200, 196]
    img[int(1.4 * t):int(2.6 * t), int(0.6 * t):int(3.4 * t)] = [252, 252, 246]       # light panel
    return img.clip(0, 255)


def door(rng, w=256, h=490):
    img = np.ones((h, w, 3)) * np.array([196, 160, 112]) + _noise(rng, h, w, 4)
    for x in range(0, w, 7):                                         # wood grain
        img[:, x:x + 1] -= rng.uniform(4, 12)
    img[int(0.12 * h):int(0.42 * h), int(0.30 * w):int(0.70 * w)] = [150, 175, 185]   # vision window
    img[int(0.50 * h):int(0.58 * h), int(0.75 * w):int(0.90 * w)] = [190, 192, 196]   # push plate
    img[:, :5] = img[:, -5:] = [120, 96, 70]
    img[:5] = img[-5:] = [120, 96, 70]
    return img.clip(0, 255)


def ensure(out: Path) -> dict:
    """Write the textures into out/ (once per VERSION) and return their absolute paths."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    paths = {}
    for name, fn in (("floor", floor), ("wall", wall), ("ceiling", ceiling), ("door", door)):
        p = out / f"{name}_v{VERSION}.png"
        if not p.is_file():
            _png(p, fn(rng))
        paths[name] = str(p.resolve())
    return paths
