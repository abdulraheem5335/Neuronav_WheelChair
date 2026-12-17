import sys
from pathlib import Path

MVP_ROOT = Path(__file__).resolve().parents[4]
GAZEBO_PKG = Path(__file__).resolve().parents[1]

for p in (str(MVP_ROOT), str(GAZEBO_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)
