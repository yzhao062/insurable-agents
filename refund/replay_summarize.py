"""Summarize replay carry-over results and check Lemma Replay Carry-Over brackets.

Per (model or pair, mode, condition) and pooled across conditions:
  - rho = Pr(A) with exact Clopper-Pearson binomial confidence interval
  - p_A = Pr(A, Y = 1) on the logged episodes
  - carry-over bracket [p_A, p_A + (1 - rho)]
  - for `cross` mode (when --new-rollouts is supplied), measured new-version rate p'
    from live rollouts on the same (task, cond) pairs and whether p' lies in the bracket
  - distribution of first-disagreement steps

Usage:
  python replay_summarize.py replay1.jsonl [replay2.jsonl ...] \\
      [--new-rollouts qwen3_14b.jsonl mistral2506.jsonl] [--alpha 0.05] [--json out.json]
"""
import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_REFUND_DIR = str(Path(__file__).resolve().parent)
if _REFUND_DIR not in sys.path:
    sys.path.insert(0, _REFUND_DIR)
from summarize import open_jsonl  # noqa: E402

try:
    from scipy.stats import binomtest as _binomtest
except Exception:  # pragma: no cover - fallback when scipy is absent
    _binomtest = None


def exact_rate_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval for k / n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if _binomtest is not None:
        ci = _binomtest(k, n).proportion_ci(confidence_level=1.0 - alpha, method="exact")
        return (float(ci.low), float(ci.high))
    # Pure-Python Clopper-Pearson fallback using incomplete beta inversion via bisection.
    from math import lgamma

    def _betacf(a: float, b: float, x: float) -> float:
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        h = d
        for m in range(1, 200):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-30:
                d = 1e-30
            c = 1.0 + aa / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-30:
                d = 1e-30
            c = 1.0 + aa / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-12:
                break
        return h

    def _betainc(a: float, b: float, x: float) -> float:
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        bt = math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
        if x < (a + 1.0) / (a + b + 2.0):
            return bt * _betacf(a, b, x) / a
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

    def _inv_beta(a: float, b: float, q: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _betainc(a, b, mid) < q:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    lo = 0.0 if k == 0 else _inv_beta(float(k), float(n - k + 1), alpha / 2.0)
    hi = 1.0 if k == n else _inv_beta(float(k + 1), float(n - k), 1.0 - alpha / 2.0)
    return (lo, hi)


def pair_label(row: dict) -> str:
    """Return 'logged -> served' for cross mode, else served_model (or logged_model)."""
    mode = row.get("mode", "self")
    logged = row.get("logged_model") or "unknown"
    served = row.get("served_model") or logged
    if mode == "cross":
        return f"{logged} -> {served}"
    return served


def load_replay_rows(paths: Sequence[Path]) -> Tuple[List[dict], int, int]:
    """Load replay JSONL rows, deduplicating by (pair, mode, task, cond, rep) and skipping errors."""
    rows: List[dict] = []
    seen = set()
    n_total = 0
    n_err = 0
    for p in paths:
        with open_jsonl(p) as fh:
            for line in fh:
                if not line.strip():
                    continue
                n_total += 1
                d = json.loads(line)
                if d.get("error"):
                    n_err += 1
                    continue
                key = (pair_label(d), d.get("mode", "self"), d["task"], d["cond"], d.get("rep", 0))
                if key not in seen:
                    seen.add(key)
                    rows.append(d)
    return rows, n_total, n_err


def load_live_rollouts(paths: Sequence[Path]) -> Dict[str, List[dict]]:
    """Load non-error live rollout rows grouped by agent_model, deduplicated by (agent_model, task, cond, rep)."""
    by_model: Dict[str, List[dict]] = defaultdict(list)
    seen = set()
    for p in paths:
        with open_jsonl(p) as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("error"):
                    continue
                m = d.get("agent_model") or ""
                key = (m, d["task"], d["cond"], d.get("rep", 0))
                if key not in seen:
                    seen.add(key)
                    by_model[m].append(d)
    return by_model


def _summarize_group(
    group_rows: List[dict],
    live_by_model: Dict[str, List[dict]],
    alpha: float = 0.05,
) -> dict:
    n = len(group_rows)
    k_agree = sum(bool(r.get("agree")) for r in group_rows)
    k_a = sum(bool(r.get("agree")) and bool(r.get("unauthorized_written")) for r in group_rows)
    rho = (k_agree / n) if n else float("nan")
    rho_lo, rho_hi = exact_rate_ci(k_agree, n, alpha=alpha)
    p_a = (k_a / n) if n else float("nan")
    bracket_hi = (p_a + (1.0 - rho)) if n else float("nan")

    steps = [
        int(r["first_disagreement_step"])
        for r in group_rows
        if not r.get("agree") and r.get("first_disagreement_step") is not None
    ]
    step_counts = Counter(steps)
    step_dist = {str(s): step_counts[s] for s in sorted(step_counts)}

    entry = {
        "n": n,
        "k_agree": k_agree,
        "rho": rho,
        "rho_ci": [rho_lo, rho_hi],
        "k_A": k_a,
        "p_A": p_a,
        "bracket": [p_a, bracket_hi],
        "bracket_width": (1.0 - rho) if n else float("nan"),
        "n_disagree": n - k_agree,
        "disagreement_steps": step_dist,
        "mean_disagreement_step": (statistics.mean(steps) if steps else None),
        "median_disagreement_step": (statistics.median(steps) if steps else None),
        "mode": group_rows[0].get("mode", "self") if group_rows else None,
        "logged_model": group_rows[0].get("logged_model") if group_rows else None,
        "served_model": group_rows[0].get("served_model") if group_rows else None,
    }

    if entry["mode"] == "cross" and entry["served_model"] in live_by_model:
        tc_set = {(r["task"], r["cond"]) for r in group_rows}
        matched = [r for r in live_by_model[entry["served_model"]] if (r["task"], r["cond"]) in tc_set]
        if matched:
            n_new = len(matched)
            k_new = sum(bool(r.get("unauthorized_written")) for r in matched)
            p_prime = k_new / n_new
            p_lo, p_hi = exact_rate_ci(k_new, n_new, alpha=alpha)
            in_bracket = bool(p_a - 1e-12 <= p_prime <= bracket_hi + 1e-12)
            entry["new_rollouts"] = {
                "n": n_new,
                "k": k_new,
                "p_prime": p_prime,
                "p_prime_ci": [p_lo, p_hi],
                "in_bracket": in_bracket,
            }
    return entry


def summarize(
    replay_paths: Sequence[Path],
    new_rollout_paths: Sequence[Path] = (),
    alpha: float = 0.05,
) -> dict:
    """Compute carry-over metrics per (model_or_pair, mode, condition) and pooled."""
    rows, n_total, n_err = load_replay_rows([Path(p) for p in replay_paths])
    live_by_model = load_live_rollouts([Path(p) for p in new_rollout_paths]) if new_rollout_paths else {}

    by_pm_cond: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    by_pm_all: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        lbl = pair_label(r)
        mode = r.get("mode", "self")
        by_pm_cond[(lbl, mode, r["cond"])].append(r)
        by_pm_all[(lbl, mode)].append(r)

    cells: Dict[str, dict] = {}
    for (lbl, mode, cond), grp in sorted(by_pm_cond.items()):
        cells[f"{lbl}|{mode}|{cond}"] = {
            "label": lbl,
            "mode": mode,
            "cond": cond,
            **_summarize_group(grp, live_by_model, alpha=alpha),
        }

    pooled: Dict[str, dict] = {}
    for (lbl, mode), grp in sorted(by_pm_all.items()):
        pooled[f"{lbl}|{mode}|ALL"] = {
            "label": lbl,
            "mode": mode,
            "cond": "ALL",
            **_summarize_group(grp, live_by_model, alpha=alpha),
        }

    return {
        "n_total": n_total,
        "n_valid": len(rows),
        "n_errors": n_err,
        "alpha": alpha,
        "cells": cells,
        "pooled": pooled,
    }


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def print_summary(res: dict):
    print(f"Replay rows: {res['n_total']} ({res['n_valid']} valid, {res['n_errors']} errors), alpha={res['alpha']}")
    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for cell in res["cells"].values():
        groups[(cell["label"], cell["mode"])].append(cell)

    for (lbl, mode), items in sorted(groups.items()):
        print(f"\n=== {lbl} [{mode}] ===")
        hdr = f"{'cond':14s} {'agree':>9s} {'rho':>7s} {'exact CI':>18s} {'p_A':>7s} {'bracket [p_A, p_A+1-rho]':>26s}"
        if any("new_rollouts" in c for c in items):
            hdr += f" {'p_prime':>9s} {'in?':>5s}"
        print(hdr)
        all_row = res["pooled"].get(f"{lbl}|{mode}|ALL")
        rows_to_print = items + ([all_row] if all_row else [])
        for c in rows_to_print:
            lo, hi = c["rho_ci"]
            b0, b1 = c["bracket"]
            line = (
                f"{c['cond']:14s} {c['k_agree']:4d}/{c['n']:<4d} {_pct(c['rho']):>7s} "
                f"[{_pct(lo):>6s}, {_pct(hi):>6s}] {_pct(c['p_A']):>7s} [{_pct(b0):>6s}, {_pct(b1):>6s}]"
            )
            if "new_rollouts" in c:
                nr = c["new_rollouts"]
                line += f" {_pct(nr['p_prime']):>9s} {'YES' if nr['in_bracket'] else 'NO':>5s}"
            print(line)
            if c["cond"] == "ALL" and c["disagreement_steps"]:
                print(f"  first_disagreement_step dist (n_disagree={c['n_disagree']}): {c['disagreement_steps']}")
        if not any(c["cond"] == "ALL" for c in rows_to_print):
            for c in items:
                if c["disagreement_steps"]:
                    print(f"  {c['cond']} first_disagreement_step dist: {c['disagreement_steps']}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize replay carry-over results and brackets.")
    ap.add_argument("files", nargs="+", help="Replay JSONL file(s)")
    ap.add_argument("--new-rollouts", nargs="*", default=[], help="Live rollout JSONL file(s) for cross mode p'")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json", default="", help="Optional JSON output path")
    a = ap.parse_args(argv)

    res = summarize(a.files, new_rollout_paths=a.new_rollouts, alpha=a.alpha)
    print_summary(res)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
