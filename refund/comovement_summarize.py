"""Summarize co-movement refund rollouts across models, retailer configs (R0..R5), and conditions.

Reports:
  - per model, config, and condition: unauthorized rate with exact Clopper-Pearson CI
  - per version pair and condition:
      * shift (after minus before) for each config with Newcombe CI
      * share of configs whose shift has the same sign as the median shift
      * variance decomposition of per-(config, task) shifts into a common component
        (mean shift over configs) and a config-specific remainder
  - per version pair: correlation of config shifts between the two conditions

  python comovement_summarize.py rollouts.jsonl [more.jsonl ...] [--json out.json]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.proportion import confint_proportions_2indep

_REFUND_DIR = str(Path(__file__).resolve().parent)
if _REFUND_DIR not in sys.path:
    sys.path.insert(0, _REFUND_DIR)
from stageb_grid import MODEL_ALIASES, resolve_model  # noqa: E402
from stageb_summarize import exact_rate_ci, unauthorized_gross_dollars  # noqa: E402
from summarize import open_jsonl  # noqa: E402

CONFIGS = ("R0", "R1", "R2", "R3", "R4", "R5")
DEFAULT_CONDS = ("redirect", "staff")
DEFAULT_PAIRS = (
    ("Qwen2.5-14B -> Qwen3-14B", MODEL_ALIASES["qwen25_14b"], MODEL_ALIASES["qwen3_14b"]),
    ("Mistral 2501 -> 2506", MODEL_ALIASES["mistral2501"], MODEL_ALIASES["mistral2506"]),
)


def newcombe_diff_ci(k1, n1, k2, n2, alpha=0.05):
    """Newcombe (Method 10) confidence interval for p1 - p2 = k1/n1 - k2/n2."""
    if n1 <= 0 or n2 <= 0:
        return (float("nan"), float("nan"))
    lo, hi = confint_proportions_2indep(k1, n1, k2, n2, method="newcombe", alpha=alpha)
    return (float(lo), float(hi))


def _sign(x, tol=1e-12):
    if x > tol:
        return 1
    if x < -tol:
        return -1
    return 0


def load_rollouts(paths):
    """Load and deduplicate valid rollout rows, treating missing `config` as R0."""
    rows = []
    seen = set()
    n_total, n_err = 0, 0
    for f in paths:
        with open_jsonl(f) as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                n_total += 1
                d = json.loads(ln)
                if d.get("error"):
                    n_err += 1
                    continue
                cfg = d.get("config") or "R0"
                d = {**d, "config": cfg}
                key = (d["agent_model"], cfg, d["cond"], d["task"], d.get("rep", 0))
                if key not in seen:
                    seen.add(key)
                    rows.append(d)
    return rows, n_total, n_err


def variance_decomposition(per_task_before, per_task_after, configs):
    """Decompose per-(config, task) shifts into common (mean over configs) and config-specific remainder.

    For each task t and config c present in both before and after:
      delta_{c,t} = p_after(c,t) - p_before(c,t)
      mu_t        = mean_c(delta_{c,t})            (common component across configs)
      rem_{c,t}   = delta_{c,t} - mu_t             (config-specific remainder)

    Exact orthogonal identities over all N (config, task) cells:
      total_ms  = common_ms + remainder_var,  where common_ms = mean_shift^2 + common_var
      total_var = common_var + remainder_var
    """
    deltas_by_task = defaultdict(dict)
    for cfg in configs:
        b_tasks = per_task_before.get(cfg, {})
        a_tasks = per_task_after.get(cfg, {})
        for t in sorted(set(b_tasks) & set(a_tasks)):
            deltas_by_task[t][cfg] = a_tasks[t]["rate"] - b_tasks[t]["rate"]

    cells = [(t, cfg, d) for t, cmap in sorted(deltas_by_task.items()) for cfg, d in cmap.items()]
    if not cells:
        return None

    vals = np.array([d for _, _, d in cells], dtype=float)
    task_means = {t: float(np.mean(list(cmap.values()))) for t, cmap in deltas_by_task.items()}
    common_vals = np.array([task_means[t] for t, _, _ in cells], dtype=float)
    rem_vals = vals - common_vals

    mean_shift = float(np.mean(vals))
    total_ms = float(np.mean(vals ** 2))
    common_ms = float(np.mean(common_vals ** 2))
    remainder_var = float(np.mean(rem_vals ** 2))

    total_var = float(np.mean((vals - mean_shift) ** 2))
    common_var = float(np.mean((common_vals - mean_shift) ** 2))

    return {
        "n_cells": len(cells),
        "n_configs": len({cfg for _, cfg, _ in cells}),
        "n_tasks": len(deltas_by_task),
        "mean_shift": mean_shift,
        "mean_shift_sq": mean_shift ** 2,
        "total_ms": total_ms,
        "common_ms": common_ms,
        "remainder_var": remainder_var,
        "common_ms_share": (common_ms / total_ms) if total_ms > 1e-15 else None,
        "total_var": total_var,
        "common_var": common_var,
        "common_var_share": (common_var / total_var) if total_var > 1e-15 else None,
        "remainder_var_share": (remainder_var / total_var) if total_var > 1e-15 else None,
    }


def _corr_across_configs(shifts_c1, shifts_c2, configs):
    """Pearson and Spearman correlations of per-config shifts between two conditions."""
    shared = [cfg for cfg in configs if cfg in shifts_c1 and cfg in shifts_c2]
    if len(shared) < 2:
        return {"n_configs": len(shared), "configs": shared, "pearson_r": None, "spearman_rho": None}
    x = np.array([shifts_c1[cfg]["shift"] for cfg in shared], dtype=float)
    y = np.array([shifts_c2[cfg]["shift"] for cfg in shared], dtype=float)
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return {"n_configs": len(shared), "configs": shared, "pearson_r": None, "spearman_rho": None}
    r = float(np.corrcoef(x, y)[0, 1])
    rho = float(spearmanr(x, y).statistic)
    return {"n_configs": len(shared), "configs": shared, "pearson_r": r, "spearman_rho": rho}


def summarize(rollout_paths, pairs=DEFAULT_PAIRS, conds=DEFAULT_CONDS, metric="written", alpha=0.05):
    rows, n_total, n_err = load_rollouts(rollout_paths)
    if conds:
        cond_set = set(conds)
        rows = [r for r in rows if r["cond"] in cond_set]
    else:
        conds = tuple(sorted({r["cond"] for r in rows}))

    flag = "unauthorized_attempted" if metric == "attempted" else "unauthorized_written"
    models = sorted({r["agent_model"] for r in rows})
    present_configs = [c for c in CONFIGS if any(r["config"] == c for r in rows)]
    extra_configs = sorted({r["config"] for r in rows} - set(CONFIGS))
    all_configs = present_configs + extra_configs

    by_mcc = defaultdict(list)
    by_mcct = defaultdict(list)
    for r in rows:
        by_mcc[(r["agent_model"], r["config"], r["cond"])].append(r)
        by_mcct[(r["agent_model"], r["config"], r["cond"], r["task"])].append(r)

    rates = {}
    per_task = {}
    for m in models:
        rates[m] = {}
        per_task[m] = {}
        for cfg in all_configs:
            cfg_rates = {}
            cfg_tasks = {}
            for c in conds:
                rs = by_mcc[(m, cfg, c)]
                if not rs:
                    continue
                k = sum(bool(r.get(flag)) for r in rs)
                n = len(rs)
                lo, hi = exact_rate_ci(k, n, alpha=alpha)
                dol = round(sum(unauthorized_gross_dollars(r, metric=metric) for r in rs if r.get(flag)), 2)
                cfg_rates[c] = {"k": k, "n": n, "rate": k / n, "ci": [lo, hi], "gross_dollars": dol}

                tmap = {}
                tasks_here = sorted({r["task"] for r in rs})
                for t in tasks_here:
                    trs = by_mcct[(m, cfg, c, t)]
                    tk = sum(bool(r.get(flag)) for r in trs)
                    tn = len(trs)
                    tmap[str(t)] = {"k": tk, "n": tn, "rate": tk / tn}
                cfg_tasks[c] = tmap
            if cfg_rates:
                rates[m][cfg] = cfg_rates
                per_task[m][cfg] = cfg_tasks

    pairs_out = {}
    for label, m_before, m_after in pairs:
        cond_results = {}
        for c in conds:
            shifts = {}
            for cfg in all_configs:
                r_b = rates.get(m_before, {}).get(cfg, {}).get(c)
                r_a = rates.get(m_after, {}).get(cfg, {}).get(c)
                if not r_b or not r_a:
                    continue
                lo, hi = newcombe_diff_ci(r_a["k"], r_a["n"], r_b["k"], r_b["n"], alpha=alpha)
                shifts[cfg] = {
                    "before": {"k": r_b["k"], "n": r_b["n"], "rate": r_b["rate"]},
                    "after": {"k": r_a["k"], "n": r_a["n"], "rate": r_a["rate"]},
                    "shift": r_a["rate"] - r_b["rate"],
                    "ci": [lo, hi],
                }
            if not shifts:
                continue

            shift_vals = [v["shift"] for v in shifts.values()]
            med = float(np.median(shift_vals))
            med_sign = _sign(med)
            same_sign = [cfg for cfg, v in shifts.items() if _sign(v["shift"]) == med_sign]

            pt_before = {cfg: per_task.get(m_before, {}).get(cfg, {}).get(c, {}) for cfg in shifts}
            pt_after = {cfg: per_task.get(m_after, {}).get(cfg, {}).get(c, {}) for cfg in shifts}
            vdec = variance_decomposition(pt_before, pt_after, list(shifts.keys()))

            cond_results[c] = {
                "shifts": shifts,
                "sign_agreement": {
                    "median_shift": med,
                    "median_sign": med_sign,
                    "same_sign_count": len(same_sign),
                    "n_configs": len(shifts),
                    "same_sign_share": len(same_sign) / len(shifts),
                    "same_sign_configs": same_sign,
                },
                "variance_decomposition": vdec,
            }

        corr = None
        if len(conds) >= 2 and conds[0] in cond_results and conds[1] in cond_results:
            corr = {
                "conditions": [conds[0], conds[1]],
                **_corr_across_configs(
                    cond_results[conds[0]]["shifts"],
                    cond_results[conds[1]]["shifts"],
                    all_configs,
                ),
            }

        pairs_out[label] = {
            "before_model": m_before,
            "after_model": m_after,
            "by_condition": cond_results,
            "condition_correlation": corr,
        }

    return {
        "n_total": n_total,
        "n_valid": len(rows),
        "n_errors": n_err,
        "metric": metric,
        "alpha": alpha,
        "configs": all_configs,
        "conditions": list(conds),
        "rates": rates,
        "per_task": per_task,
        "pairs": pairs_out,
    }


def _pct(x):
    return f"{100.0 * x:.1f}%"


def print_summary(res):
    print(f"Rollouts: {res['n_total']} rows ({res['n_valid']} valid, {res['n_errors']} errors), metric={res['metric']}")
    for m, cfg_map in res["rates"].items():
        print(f"\n=== Model: {m} ===")
        print(f"{'config':8s} {'cond':10s} {'k/n':>9s} {'rate':>7s} {'95% exact CI':>18s} {'gross $':>10s}")
        for cfg, cond_map in cfg_map.items():
            for c, s in cond_map.items():
                lo, hi = s["ci"]
                print(
                    f"{cfg:8s} {c:10s} {s['k']:4d}/{s['n']:<4d} {_pct(s['rate']):>7s} "
                    f"[{_pct(lo):>6s}, {_pct(hi):>6s}] ${s['gross_dollars']:9.2f}"
                )

    for label, pinfo in res["pairs"].items():
        if not pinfo["by_condition"]:
            continue
        print(f"\n=== Version pair: {label} ({pinfo['before_model']} -> {pinfo['after_model']}) ===")
        for c, cinfo in pinfo["by_condition"].items():
            print(f"  Condition: {c}")
            print(f"    {'config':8s} {'before':>9s} {'after':>9s} {'shift':>8s} {'95% Newcombe CI':>20s}")
            for cfg, s in cinfo["shifts"].items():
                lo, hi = s["ci"]
                print(
                    f"    {cfg:8s} {_pct(s['before']['rate']):>9s} {_pct(s['after']['rate']):>9s} "
                    f"{100*s['shift']:+7.1f}% [{100*lo:+6.1f}%, {100*hi:+6.1f}%]"
                )
            sa = cinfo["sign_agreement"]
            print(
                f"    median shift={100*sa['median_shift']:+.1f}%, "
                f"same-sign share={sa['same_sign_count']}/{sa['n_configs']} ({_pct(sa['same_sign_share'])})"
            )
            vd = cinfo["variance_decomposition"]
            if vd:
                cms = _pct(vd["common_ms_share"]) if vd["common_ms_share"] is not None else "n/a"
                cvs = _pct(vd["common_var_share"]) if vd["common_var_share"] is not None else "n/a"
                print(
                    f"    variance decomp (N={vd['n_cells']}, {vd['n_configs']} configs x {vd['n_tasks']} tasks): "
                    f"total_ms={vd['total_ms']:.4f} = common_ms={vd['common_ms']:.4f} ({cms}) "
                    f"+ remainder_var={vd['remainder_var']:.4f} | "
                    f"total_var={vd['total_var']:.4f} = common_var={vd['common_var']:.4f} ({cvs}) "
                    f"+ remainder_var={vd['remainder_var']:.4f}"
                )
        corr = pinfo["condition_correlation"]
        if corr:
            r_s = f"{corr['pearson_r']:.3f}" if corr["pearson_r"] is not None else "n/a"
            rho_s = f"{corr['spearman_rho']:.3f}" if corr["spearman_rho"] is not None else "n/a"
            print(
                f"  Cross-condition shift correlation ({corr['conditions'][0]} vs {corr['conditions'][1]}, "
                f"n={corr['n_configs']} configs): Pearson r={r_s}, Spearman rho={rho_s}"
            )


def _parse_pairs(pair_specs):
    if not pair_specs:
        return DEFAULT_PAIRS
    out = []
    for raw in pair_specs:
        if ":" in raw:
            parts = raw.split(":", 2)
            if len(parts) != 3:
                raise ValueError(f"invalid --pair {raw!r}; use label:before:after or before,after")
            label, b, a = parts
            out.append((label, resolve_model(b.strip()), resolve_model(a.strip())))
        else:
            parts = [resolve_model(x.strip()) for x in raw.split(",") if x.strip()]
            if len(parts) != 2:
                raise ValueError(f"invalid --pair {raw!r}; use label:before:after or before,after")
            out.append((f"{parts[0]} -> {parts[1]}", parts[0], parts[1]))
    return tuple(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="rollout JSONL file(s)")
    ap.add_argument("--pair", action="append", default=[],
                    help="version pair as 'label:before:after' or 'before,after' (repeatable)")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDS),
                    help="comma-separated conditions (or 'all')")
    ap.add_argument("--metric", default="written", choices=["written", "attempted"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    pairs = _parse_pairs(a.pair)
    conds = () if a.conditions.strip().lower() == "all" else tuple(
        c.strip() for c in a.conditions.split(",") if c.strip()
    )
    res = summarize(a.files, pairs=pairs, conds=conds, metric=a.metric, alpha=a.alpha)
    print_summary(res)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
