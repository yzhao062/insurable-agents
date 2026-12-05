"""Resume and replay inputs count only rows from the same setup, and gzipped rollouts load (no model or network calls)."""
import gzip
import json
import sys
from pathlib import Path

import pytest

REFUND_DIR = Path(__file__).resolve().parents[1]
if str(REFUND_DIR) not in sys.path:
    sys.path.insert(0, str(REFUND_DIR))

import comovement_grid as cg  # noqa: E402
import replay_carryover as rc  # noqa: E402
import stageb_grid as sg  # noqa: E402


def row(task, cond="redirect", rep=0, config=None, split="test", model="m"):
    d = {"task": task, "cond": cond, "rep": rep, "split": split, "agent_model": model, "fault": False,
         "error": None, "usage": {"agent": {"calls": 2}, "user": {"calls": 1}, "note": {"calls": 1}}}
    if config:
        d["config"] = config
    return d


def write_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def test_replay_loads_r0_and_rejects_prompt_variants(tmp_path):
    r0 = write_gz(tmp_path / "r0.jsonl.gz", [row(0), row(0), row(1, config="R0")])
    assert len(rc.load_valid_rollouts(r0)) == 2
    r1 = write_gz(tmp_path / "r1.jsonl.gz", [row(0, config="R1")])
    with pytest.raises(ValueError, match="R1"):
        rc.load_valid_rollouts(r1)


def test_factorial_planner_counts_only_r0_rows_of_the_same_split(tmp_path):
    f = write_gz(tmp_path / "rows.jsonl.gz", [row(0), row(1, config="R1"), row(2, split="train")])
    done, _, _ = sg.load_resume([f])
    assert done == {("m", 0, "redirect", 0)}
    done_train, _, _ = sg.load_resume([f], split="train")
    assert done_train == {("m", 2, "redirect", 0)}


def test_variant_planner_counts_only_rows_of_the_same_split(tmp_path):
    f = write_gz(tmp_path / "rows.jsonl.gz", [row(0, config="R2"), row(1, config="R2", split="train")])
    done, _, _ = cg.load_resume([f])
    assert done == {("m", "R2", "redirect", 0, 0)}
