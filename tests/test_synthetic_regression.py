"""Regression test: synthetic generator -> build_playbook.py must return the known solution.

make_synthetic.py (seed 1) lets team 0 play a 4-3-3. Expected: the 4-3-3 shape in and out of
possession, and six recurring plays.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def playbook(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synthetic")
    subprocess.run([sys.executable, str(ROOT / "make_synthetic.py")], cwd=tmp, check=True)
    subprocess.run([sys.executable, str(ROOT / "build_playbook.py"), "--tracks", "demo_tracks.csv",
                    "--team", "0", "--out", "out"], cwd=tmp, check=True)
    return json.loads((tmp / "out" / "playbook.json").read_text()), tmp / "out"


def test_formation_is_433(playbook):
    pb, _ = playbook
    assert pb["formations"]["in_possession"]["shape"] == "4-3-3"
    assert pb["formations"]["out_of_possession"]["shape"] == "4-3-3"


def test_six_recurring_plays(playbook):
    pb, _ = playbook
    assert len(pb["plays"]) == 6
    assert all(p["count"] >= 3 for p in pb["plays"])
    assert pb["sequences_in_a_recurring_play"] == sum(p["count"] for p in pb["plays"])


def test_outputs_written(playbook):
    _, out = playbook
    for name in ("playbook.json", "plays.png", "shape.png"):
        assert (out / name).stat().st_size > 0
