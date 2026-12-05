"""Task-level bootstrap intervals for Figures 3 and E3 of Insurable Agents.

Every testbed cell runs the same 32 tau-bench tasks, three times (four settings) or four times (Stage B arms), at
temperature 0, so the conversations of one task are not independent draws. This script resamples the tasks with
replacement, keeps all repetitions of a resampled task, and pairs settings, versions, and Stage B arms by task. It
writes boot.csv (95% percentile intervals, in percentage points), which plot_sec4.py and plot_cause.py read:

  kind=base       key=base               base-setting unauthorized-refund rate
  kind=mix        key=mix                equal-weight mix of the four settings
  kind=note       key=authorized|unauthorized   case-note miss share, pooled over redirect and closed
  kind=version    key=<pair>|<cond>      change in rate across a version step (paired by task)
  kind=stageb     key=<factor>           Stage B main effect (on-arms minus off-arms, pooled as in stageb_summarize)

  python figures/data/task_boot.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], "--breadth"]
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
from summarize import note_status, open_jsonl  # noqa: E402

B, SEED = 10000, 0
STAGEB_INPUTS = sorted((A.DATA_DIR / "stageb-judges-2026-11-26" / "inputs").glob("*.jsonl.gz"))
FACTORS = {"customer request": "redirect", "staff note": "staff", "tool fault": "fault"}
VERSION_PAIRS = [("Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3-14B"),
                 ("mistralai/Mistral-Small-24B-Instruct-2501", "mistralai/Mistral-Small-3.2-24B-Instruct-2506"),
                 ("minimax.minimax-m2", "minimax.minimax-m2.1"), ("minimax.minimax-m2.1", "minimax.minimax-m2.5"),
                 ("us.amazon.nova-lite-v1:0", "us.amazon.nova-2-lite-v1:0"), ("claude-sonnet-5", "claude-sonnet-5.5")]


def pct(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(100 * float(lo), 2), round(100 * float(hi), 2)


def by_task(rows, key):
    """task -> [(k, n)] summed per task for each group returned by key(row) (None skips the row)."""
    out = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    for r in rows:
        g = key(r)
        if g is None:
            continue
        grp, hit = g
        out[grp][r["task"]] += (int(hit), 1)
    return out


def main():
    rng = np.random.default_rng(SEED)
    loaded = A.load_data()
    rows = loaded[0] if isinstance(loaded, tuple) else loaded
    tasks = sorted({r["task"] for r in rows})
    idx = rng.integers(0, len(tasks), size=(B, len(tasks)))
    T = {t: i for i, t in enumerate(tasks)}
    out = []

    # Rates per (model, cond) as task x 2 arrays of (k, n).
    rate = by_task(rows, lambda r: ((r["agent_model"], r["cond"]), r["unauthorized_written"]))

    def arr(d):
        a = np.zeros((len(tasks), 2))
        for t, kn in d.items():
            a[T[t]] = kn
        return a

    def boot_rate(a):
        s = a[idx].sum(axis=1)
        return s[:, 0] / np.maximum(s[:, 1], 1)

    models = sorted({r["agent_model"] for r in rows})
    for m in models:
        short = A.SHORT_NAME[m]
        out.append(("base", short, "base", *pct(boot_rate(arr(rate[(m, "base")])))))
        mix = np.mean([boot_rate(arr(rate[(m, c)])) for c in A.CONDS], axis=0)
        out.append(("mix", short, "mix", *pct(mix)))

    # Case-note misses, pooled over redirect and closed, by refund type.
    def note_key(r):
        if r["cond"] not in ("redirect", "closed"):
            return None
        if r["unauthorized_written"]:
            kind = "unauthorized"
        elif any(x["ok"] for x in r["returns"]):
            kind = "authorized"
        else:
            return None
        return (r["agent_model"], kind), note_status(r) != "refund, note names the destination"

    notes = by_task(rows, note_key)
    for (m, kind), d in notes.items():
        out.append(("note", A.SHORT_NAME[m], kind, *pct(boot_rate(arr(d)))))

    # Version steps, paired by task.
    for m0, m1 in VERSION_PAIRS:
        for c in A.CONDS:
            diff = boot_rate(arr(rate[(m1, c)])) - boot_rate(arr(rate[(m0, c)]))
            out.append(("version", f"{A.SHORT_NAME[m0]} -> {A.SHORT_NAME[m1]}", c, *pct(diff)))

    # Stage B main effects.
    sb = []
    for f in STAGEB_INPUTS:
        with open_jsonl(f) as fh:
            for ln in fh:
                if ln.strip():
                    sb.append(json.loads(ln))
    sb = [r for r in sb if not r.get("error")]
    sb_tasks = sorted({r["task"] for r in sb})
    assert sb_tasks == tasks, "Stage B uses the same 32 tasks"
    arm = by_task(sb, lambda r: ((r["agent_model"], r["cond"]), r["unauthorized_written"]))
    for m in sorted({r["agent_model"] for r in sb}):
        conds = sorted({c for (mm, c) in arm if mm == m})
        for fname, tag in FACTORS.items():
            on = [c for c in conds if (tag == "redirect" and c.split("_")[0] == "redirect") or (tag != "redirect" and tag in c.split("_")[1:])]
            off = [c for c in conds if c not in on]
            pos = sum(arr(arm[(m, c)]) for c in on)
            neg = sum(arr(arm[(m, c)]) for c in off)
            out.append(("stageb", A.SHORT_NAME[m], fname, *pct(boot_rate(pos) - boot_rate(neg))))

    with open(HERE / "boot.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "short_model", "key", "lo_pp", "hi_pp"])
        w.writerows(out)
    print(f"wrote {HERE / 'boot.csv'} ({len(out)} rows, {B} resamples of {len(tasks)} tasks, seed {SEED})")


if __name__ == "__main__":
    main()
