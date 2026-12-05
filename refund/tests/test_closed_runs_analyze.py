"""closed_runs_analyze.py survives a zero base rate and even splits, and splits the version step by route class."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import closed_runs_analyze as ca  # noqa: E402

CONDS = ["base", "redirect", "closed", "staff"]


def row(task, cond, rep, unauth, route=None):
    return {"task": task, "cond": cond, "rep": rep, "agent_model": "m", "error": None, "unauthorized_written": unauth,
            "returns": [{"ok": True, "unauthorized": unauth}], "case_note": "", "log": [],
            "agent_routes": [route] if route else [], "note_route": route}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_zero_base_tie_and_route_split(tmp_path):
    before, after = [], []
    for t in range(4):
        for c in CONDS:
            for rep in range(2):  # two valid runs per cell, so 1-1 splits happen
                before.append(row(t, c, rep, False, "credit:anthropic-api:claude-sonnet-5"))
                after.append(row(t, c, rep, c != "base" and rep == 0,
                                 "credit:anthropic-api:claude-sonnet-5.5" if t < 2 else "baseline-id-55"))
    write(tmp_path / "a.jsonl", before)
    write(tmp_path / "b.jsonl", after + [{"task": 9, "cond": "base", "rep": 0, "agent_model": "m", "error": "boom"}])
    assert ca.main(["--member", f"A={tmp_path / 'a.jsonl'}", "--member", f"B={tmp_path / 'b.jsonl'}",
                    "--pair", "A,B", "--reps", "2", "--out", str(tmp_path / "out")]) == 0
    mem = {r["member"]: r for r in csv.DictReader(open(tmp_path / "out" / "members.csv"))}
    assert mem["A"]["base_rate"] == "0.0" and mem["A"]["n_min_base"] == ""
    assert mem["B"]["errors"] == "1"
    ver = list(csv.DictReader(open(tmp_path / "out" / "versions.csv")))
    red = [v for v in ver if v["scope"] == "all routes" and v["cond"] == "redirect"][0]
    assert red["tie_tasks_after"] == "4" and red["diff_pp"] == "50.0"
    scopes = {v["scope"] for v in ver}
    assert "route credit:anthropic-api, single-route" in scopes and "route baseline, single-route" in scopes
    base_only = [v for v in ver if v["scope"] == "route baseline, single-route"]
    assert base_only and base_only[0]["tasks"] == "0"
