import os
from pathlib import Path

_CACHE = Path(__file__).resolve().parents[1] / ".cache"
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "matplotlib"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE / "ultralytics"))
