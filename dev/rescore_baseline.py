"""Scores the cached baseline outputs (key e3cd711231) with the current bench.py. No model run."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import bench
bench.pipeline_key = lambda stride: "e3cd711231"
sys.argv = ["bench.py", "--split", "valid", "--no-extract",
            "--tag", "baseline outputs (e3cd711231) rescored with the current bench.py (CLEAR-MOT, pass GT 0.5 m)"]
bench.main()
# afterwards: rename results/per_clip_valid_e3cd711231.csv to per_clip_valid_e3cd711231_rescored_<git>.csv
