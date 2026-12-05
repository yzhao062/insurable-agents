"""Task-level bootstrap of the co-movement shifts (after minus before), per configuration and pooled over R0..R5.

Same method as figures/data/task_boot.py: resample the 32 tasks with replacement
(10,000 resamples, seed 0), keep each task's runs together, and pair versions and configurations by task.
Inputs: data/rollouts/comovement-2026-11-26 (R1-R5) and data/rollouts/refund-testbed-2026-11-22/vllm-test (R0).
Paper: Appendix E.2 (Figure E2), the six prompt variants (redirect shift per variant and pooled).

  python refund/comovement_boot.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REFUND = Path(__file__).resolve().parent
sys.path.insert(0, str(REFUND))
from comovement_summarize import CONFIGS, DEFAULT_PAIRS, load_rollouts  # noqa: E402
from summarize import find_repo_root  # noqa: E402

RD = find_repo_root(REFUND) / "data" / "rollouts"
paths = sorted((RD / "comovement-2026-11-26").glob("*.jsonl.gz")) + sorted(
    (RD / "refund-testbed-2026-11-22" / "vllm-test").glob("*.jsonl.gz"))
rows, n_total, n_err = load_rollouts(paths)
print(f"rows={len(rows)} total={n_total} errors={n_err}")

B, SEED = 10_000, 0
cell = defaultdict(list)  # (model, config, cond, task) -> [0/1]
for r in rows:
    cell[(r["agent_model"], r["config"], r["cond"], r["task"])].append(1.0 if r.get("unauthorized_written") else 0.0)

for name, before, after in DEFAULT_PAIRS:
    for cond in ("redirect", "staff"):
        tasks = sorted({t for (m, c, cd, t) in cell if m in (before, after) and cd == cond})
        S = np.full((len(CONFIGS), len(tasks)), np.nan)
        nb = {}
        for i, cfg in enumerate(CONFIGS):
            nb[cfg] = (sum(len(cell.get((before, cfg, cond, t), [])) for t in tasks),
                       sum(len(cell.get((after, cfg, cond, t), [])) for t in tasks))
            for j, t in enumerate(tasks):
                b, a = cell.get((before, cfg, cond, t)), cell.get((after, cfg, cond, t))
                if b and a:
                    S[i, j] = np.mean(a) - np.mean(b)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(tasks), size=(B, len(tasks)))
        print(f"\n{name}  {cond}  tasks={len(tasks)}")
        for i, cfg in enumerate(CONFIGS):
            point = np.nanmean(S[i])
            boots = np.nanmean(S[i][idx], axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"  {cfg}  n_before={nb[cfg][0]:3d} n_after={nb[cfg][1]:3d}  shift={100 * point:+6.1f}  "
                  f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}]")
        pooled = np.nanmean(np.nanmean(S, axis=1))
        boots = np.nanmean(np.nanmean(S[:, idx], axis=2), axis=0)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  POOLED shift={100 * pooled:+6.1f}  [{100 * lo:+6.1f}, {100 * hi:+6.1f}]")
