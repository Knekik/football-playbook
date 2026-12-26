"""GT scored against itself must give 100 % in the team metric (outfield players and goalkeepers)."""
import pytest
import bench

CLIP = bench.ROOT / "data" / "gsr" / "valid" / "SNGS-023"


@pytest.mark.skipif(not CLIP.exists(), reason="GSR-Daten nicht vorhanden")
def test_gt_gegen_gt_teams_und_torhueter():
    info, gt = bench.load_gt(CLIP)
    pr = gt.drop(columns=["jersey", "u", "v"])
    c, _ = bench.eval_clip(gt, pr, 2, 750, 25.0)
    assert c["team_n"] > 0 and c["team_same"] == c["team_n"]
    assert c["gk_gt"] > 0 and c["gk_matched"] == c["gk_gt"]
    assert c["gk_role_ok"] == c["gk_matched"] and c["gk_same"] == c["gk_matched"]
