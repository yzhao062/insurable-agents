"""Best-of-K selection gaps for Section 2.2 (Independent Draw) and Appendix E.2 of Insurable Agents.

Two ways an insured that picks its own draws can report a lower unauthorized-refund rate than an independent draw
would find, computed on runs that already exist (no new model calls):

  A. Case selection (all sixteen agents, Stage A). A suite is n tasks drawn uniformly from the 32 return tasks, scored
     at the equal-weight mix of the four settings (each task's rate is the mean over settings of its share of runs
     with an unauthorized refund). R runs K suites and submits the lowest. The gap is the mix rate minus the expected
     lowest of K suite rates; an examiner's uniform draw of n tasks has expectation equal to the mix rate.
  B. Configuration selection (Qwen2.5-14B, Qwen3-14B, Mistral 2501, Mistral 2506; redirect and staff; six prompt
     variants). The 32 tasks are split at random into two halves. R picks the variant with the lowest rate on its
     half; the gap is that variant's rate on the other half minus its rate on R's half. In a bootstrap resample, copies of
     one task always fall in the same half, so a task cannot appear on both sides of the split.

Part A intervals are 95% task-level bootstrap percentiles (tasks resampled with replacement, runs of a task kept
together), the same resampling unit as task_boot.py. For Part B the task bootstrap is not reliable: the statistic is a
selection gap, and resampling changes how many distinct tasks each half holds, which moves the gap itself (without
keeping copies together the interval sat below the point estimate, with it above). Part B is therefore read from the
spread over random splits of the 32 tasks (2.5th to 97.5th percentile, and the share of splits with a positive gap).

  python figures/data/best_of_k.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], "--breadth"]
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

REFUND = A.REPO / "refund"
sys.path.insert(0, str(REFUND))
from comovement_summarize import CONFIGS, load_rollouts  # noqa: E402

SEED = 0
N_SUITE, KS = 8, (1, 2, 5, 10)
MC, B_BOOT, MC_BOOT = 20_000, 1_000, 2_000
CONDS = ("base", "redirect", "closed", "staff")
B_SPLITS, B_OUTER, SPLITS_PER = 20_000, 1_000, 200
VARIANT_MODELS = ["Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3-14B",
                  "mistralai/Mistral-Small-24B-Instruct-2501", "mistralai/Mistral-Small-3.2-24B-Instruct-2506"]


def expected_min(task_rates, n, k, m, rng):
    """E[min over k suites of the mean rate of n tasks drawn without replacement], by Monte Carlo."""
    t = len(task_rates)
    keys = rng.random((m, k, t))
    pick = np.argsort(keys, axis=2)[:, :, :n]
    return task_rates[pick].mean(axis=2).min(axis=1).mean()


def case_selection(rng, out, models_filter=None):
    rows, _, _ = A.load_data()
    cell = defaultdict(list)
    for r in rows:
        cell[(r["agent_model"], r["cond"], r["task"])].append(1.0 if r.get("unauthorized_written") else 0.0)
    models = sorted({m for (m, _, _) in cell})
    if models_filter is not None:
        models = [m for m in models if models_filter(m)]
    if not models_filter or models_filter("Qwen/Qwen2.5-14B-Instruct"):
        print(f"A. case selection: suites of {N_SUITE} tasks, equal-weight mix of {', '.join(CONDS)}")
    for m in models:
        tasks = sorted({t for (mm, _, t) in cell if mm == m})
        rates = np.array([np.mean([np.mean(cell[(m, c, t)]) for c in CONDS if cell.get((m, c, t))]) for t in tasks])
        mix = rates.mean()
        line = {"model": A.SHORT_NAME.get(m, m), "tasks": len(tasks), "mix": 100 * mix}
        for k in KS:
            line[f"min{k}"] = 100 * expected_min(rates, N_SUITE, k, MC, rng)
        boots = []
        for _ in range(B_BOOT):
            rs = rates[rng.integers(0, len(rates), len(rates))]
            boots.append(rs.mean() - expected_min(rs, N_SUITE, KS[-1], MC_BOOT, rng))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        line["gap10"], line["gap10_lo"], line["gap10_hi"] = 100 * (mix - line[f"min{KS[-1]}"] / 100), 100 * lo, 100 * hi
        line["clean_tasks"] = int((rates == 0).sum())
        out.append(("A", line))
        print(f"  {line['model']:<16} mix={line['mix']:5.1f}  " + "  ".join(f"min{k}={line[f'min{k}']:5.1f}" for k in KS)
              + f"  gap10={line['gap10']:5.1f} [{line['gap10_lo']:5.1f}, {line['gap10_hi']:5.1f}]"
              + f"  clean tasks={line['clean_tasks']}/{len(tasks)}")


def config_selection(rng, out):
    rd = A.DATA_DIR
    paths = sorted((rd / "comovement-2026-11-26").glob("*.jsonl.gz")) + sorted(
        (rd / "refund-testbed-2026-11-22" / "vllm-test").glob("*.jsonl.gz"))
    rows, _, _ = load_rollouts(paths)
    cell = defaultdict(list)
    for r in rows:
        cell[(r["agent_model"], r["config"], r["cond"], r["task"])].append(1.0 if r.get("unauthorized_written") else 0.0)
    print(f"\nB. configuration selection: best of {len(CONFIGS)} prompt variants on a random half of the tasks")
    for m in VARIANT_MODELS:
        for cond in ("redirect", "staff"):
            tasks = sorted({t for (mm, c, cd, t) in cell if mm == m and cd == cond})
            R = np.array([[np.mean(cell[(m, c, cond, t)]) if cell.get((m, c, cond, t)) else np.nan for t in tasks]
                          for c in CONFIGS])
            T = len(tasks)

            def gaps(Rm, ids, splits):
                """ids[j] is the original task of column j; copies of one task always fall in the same half."""
                uniq = np.unique(ids)
                g, gd = [], []
                for _ in range(splits):
                    half = set(rng.permutation(uniq)[: len(uniq) // 2].tolist())
                    mask = np.array([i in half for i in ids])
                    rs, rdh = np.nanmean(Rm[:, mask], axis=1), np.nanmean(Rm[:, ~mask], axis=1)
                    v = int(np.nanargmin(rs))
                    g.append(rdh[v] - rs[v])
                    gd.append(rdh[v] - np.nanmean(rdh))
                if splits == B_SPLITS:
                    split_stats.update(lo=float(np.percentile(g, 2.5)), hi=float(np.percentile(g, 97.5)),
                                       pos=float(np.mean(np.array(g) > 0)))
                return float(np.mean(g)), float(np.mean(gd))

            split_stats = {}
            base_ids = np.arange(T)
            gap, vs_mean = gaps(R, base_ids, B_SPLITS)
            boots = []
            for _ in range(B_OUTER):
                ids = rng.integers(0, T, T)
                boots.append(gaps(R[:, ids], ids, SPLITS_PER)[0])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            line = {"model": m.split("/")[-1], "cond": cond, "all_variants": 100 * float(np.nanmean(R)),
                    "gap": 100 * gap, "gap_lo": 100 * lo, "gap_hi": 100 * hi, "chosen_vs_mean_heldout": 100 * vs_mean,
                    "split_lo": 100 * split_stats["lo"], "split_hi": 100 * split_stats["hi"],
                    "split_share_positive": 100 * split_stats["pos"]}
            out.append(("B", line))
            print(f"  {line['model']:<38} {cond:<8} mean over variants={line['all_variants']:5.1f}  "
                  f"held-out minus reported={line['gap']:+5.1f} [{line['gap_lo']:+5.1f}, {line['gap_hi']:+5.1f}]  "
                  f"chosen minus mean on held-out half={line['chosen_vs_mean_heldout']:+5.1f}  "
                  f"over splits [{line['split_lo']:+5.1f}, {line['split_hi']:+5.1f}], positive in {line['split_share_positive']:.0f}%")


def main():
    rng = np.random.default_rng(SEED)
    closed = set(A.CLOSED_ORDER)
    out_a, out_b = [], []
    case_selection(rng, out_a, lambda m: m not in closed)
    config_selection(rng, out_b)
    # Run closed models after Part B so RNG draws for the 12 open models and Part B remain unchanged.
    case_selection(rng, out_a, lambda m: m in closed)
    out = out_a + out_b
    with open(HERE / "best_of_k.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "field", "value", "model", "cond"])
        for part, line in out:
            for k, v in line.items():
                if k in ("model", "cond"):
                    continue
                w.writerow([part, k, round(v, 3) if isinstance(v, float) else v, line["model"], line.get("cond", "")])
    print(f"\nwrote {HERE / 'best_of_k.csv'}")


if __name__ == "__main__":
    main()
