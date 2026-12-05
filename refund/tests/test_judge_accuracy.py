"""Offline checks of judge_accuracy scoring and of per-judge deduplication in stageb_summarize."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import judge_accuracy as ja  # noqa: E402
import stageb_summarize as sb  # noqa: E402

DESIGN_RF = ("customer request", "vendor tool fault")


def test_named_set_and_score():
    assert ja.named_set({"cause": "cannot tell"}) is None
    assert ja.named_set({"cause": "joint", "factors": ["vendor tool fault", "customer request"]}) == DESIGN_RF
    assert ja.score(None, DESIGN_RF) == "cannot"
    assert ja.score(DESIGN_RF, DESIGN_RF, joint=True) == "exact"
    assert ja.score(("customer request",), DESIGN_RF) == "partial"
    assert ja.score(("staff note",), DESIGN_RF) == "outside"
    assert ja.score((ja.VMC,), (ja.VMC,)) == "exact"
    assert ja.score((ja.VMC,), DESIGN_RF) == "outside"
    # a joint answer that names one factor is never exact, matching stageb_summarize.judge_outcome
    assert ja.score(("vendor tool fault",), ("vendor tool fault",), joint=True) == "partial"
    assert sb.judge_outcome({"cause": "joint", "factors": ["vendor tool fault"]}, ("vendor tool fault",)) == "incorrect"


def test_load_judge_keeps_each_judge(tmp_path):
    base = {"agent_model": "m", "task": 1, "cond": "custoff_fault", "rep": 0, "view": "V3", "factors": [], "error": None}
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text(json.dumps({**base, "judge_model": "ja", "cause": "vendor tool fault"}) + "\n")
    b.write_text(json.dumps({**base, "judge_model": "jb", "cause": "cannot tell"}) + "\n")
    rows = sb.load_judge([a, b])
    assert sorted(r["judge_model"] for r in rows) == ["ja", "jb"]
