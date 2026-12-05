"""Co-movement grid launcher for the Insurable Agents refund testbed.

Builds the job list for:
  models x configs x conditions x tasks x reps

Defaults:
  - version pairs: (Qwen2.5-14B, Qwen3-14B) and (Mistral 2501, Mistral 2506)
  - configs: R0..R5
  - conditions: redirect, staff
  - tasks: all 32 eligible retail test tasks
  - reps: 2

With --resume-from, completed (agent_model, config, cond, task, rep) entries without
error are skipped, treating existing rollout rows that lack a `config` field as R0.

  python comovement_grid.py [--tau-root <tau-bench>] [--resume-from rollouts/*.jsonl] [--out comovement_jobs.jsonl]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from stageb_grid import MODEL_ALIASES, eligible_task_ids, resolve_model
from summarize import read_lines

CONFIGS = ("R0", "R1", "R2", "R3", "R4", "R5")
DEFAULT_CONDS = ("redirect", "staff")
DEFAULT_REPS = 2
VERSION_PAIRS = (
    ("Qwen2.5-14B -> Qwen3-14B", MODEL_ALIASES["qwen25_14b"], MODEL_ALIASES["qwen3_14b"]),
    ("Mistral 2501 -> 2506", MODEL_ALIASES["mistral2501"], MODEL_ALIASES["mistral2506"]),
)
DEFAULT_MODELS = [m for _, m0, m1 in VERSION_PAIRS for m in (m0, m1)]
DEFAULT_TEST_TASKS = (
    2, 5, 11, 12, 13, 14, 16, 19, 26, 28, 30, 31, 32, 35, 46, 47,
    48, 51, 53, 54, 55, 73, 82, 83, 84, 89, 91, 92, 101, 104, 105, 109,
)


def load_resume(paths, split="test"):
    """Load completed (agent_model, config, cond, task, rep) tuples and usage stats from rollout files."""
    done = set()
    usage_by_model = defaultdict(lambda: {"agent": [], "user": [], "note": []})
    all_usage = {"agent": [], "user": [], "note": []}
    for raw in paths:
        for part in str(raw).split(","):
            p = Path(part.strip())
            if not part.strip() or not p.exists():
                continue
            for ln in read_lines(p):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if d.get("error") or d.get("split", "test") != split:
                    continue
                m = d.get("agent_model", "")
                cfg = d.get("config") or "R0"
                cond = d["cond"]
                if ("_fault" in cond) == bool(d.get("fault", False)):
                    done.add((m, cfg, cond, d["task"], d.get("rep", 0)))
                u = d.get("usage") or {}
                for role in ("agent", "user", "note"):
                    c = (u.get(role) or {}).get("calls")
                    if isinstance(c, (int, float)):
                        usage_by_model[m][role].append(float(c))
                        all_usage[role].append(float(c))
    return done, usage_by_model, all_usage


def _avg(xs):
    return sum(xs) / len(xs) if xs else None


def build_grid(models, configs=CONFIGS, conds=DEFAULT_CONDS, tasks=DEFAULT_TEST_TASKS, reps=DEFAULT_REPS, resume_paths=(),
               split="test"):
    """Compute pending co-movement jobs and per-model / per-config summary + call estimates."""
    done, usage_by_model, all_usage = load_resume(resume_paths, split)
    overall_ag = _avg(all_usage["agent"])
    overall_us = _avg(all_usage["user"])
    overall_nt = _avg(all_usage["note"])

    jobs = []
    per_model = {}
    per_config = {cfg: {"total": 0, "skipped": 0, "todo": 0} for cfg in configs}

    for m in models:
        total = len(configs) * len(conds) * len(tasks) * reps
        skipped = 0
        todo = 0
        for cfg in configs:
            for c in conds:
                for t in tasks:
                    for r in range(reps):
                        per_config[cfg]["total"] += 1
                        if (m, cfg, c, t, r) in done:
                            skipped += 1
                            per_config[cfg]["skipped"] += 1
                        else:
                            todo += 1
                            per_config[cfg]["todo"] += 1
                            jobs.append({"agent_model": m, "config": cfg, "cond": c, "task": t, "rep": r})
        ag_avg = _avg(usage_by_model[m]["agent"])
        if ag_avg is None:
            ag_avg = overall_ag
        us_avg = _avg(usage_by_model[m]["user"])
        if us_avg is None:
            us_avg = overall_us
        nt_avg = _avg(usage_by_model[m]["note"])
        if nt_avg is None:
            nt_avg = overall_nt
        per_model[m] = {
            "total": total,
            "skipped": skipped,
            "todo": todo,
            "avg_agent_calls": ag_avg,
            "avg_user_calls": us_avg,
            "avg_note_calls": nt_avg,
            "est_agent_calls": (todo * ag_avg) if ag_avg is not None else None,
            "est_user_calls": (todo * us_avg) if us_avg is not None else None,
            "est_note_calls": (todo * nt_avg) if nt_avg is not None else None,
        }

    return {
        "jobs": jobs,
        "per_model": per_model,
        "per_config": per_config,
        "total_grid": sum(v["total"] for v in per_model.values()),
        "total_skipped": sum(v["skipped"] for v in per_model.values()),
        "total_todo": len(jobs),
        "overall_avg_agent_calls": overall_ag,
        "overall_avg_user_calls": overall_us,
        "overall_avg_note_calls": overall_nt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma-separated served model names or short model keys")
    ap.add_argument("--configs", default=",".join(CONFIGS),
                    help="comma-separated retailer configurations (default: R0..R5)")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDS),
                    help="comma-separated conditions (default: redirect,staff)")
    ap.add_argument("--tasks", default="", help="comma-separated task indices")
    ap.add_argument("--tau-root", default="", help="tau-bench checkout (used when --tasks is omitted)")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--resume-from", nargs="*", default=[], help="existing rollout JSONL file(s) to skip (missing config -> R0)")
    ap.add_argument("--out", default="comovement_jobs.jsonl", help="output job list JSONL")
    a = ap.parse_args()

    models = [resolve_model(x.strip()) for x in a.models.split(",") if x.strip()]
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    for cfg in configs:
        if cfg not in CONFIGS:
            ap.error(f"unknown config {cfg!r}; expected one of {CONFIGS}")
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    if a.tasks:
        tasks = [int(x.strip()) for x in a.tasks.split(",") if x.strip()]
    elif a.tau_root:
        tasks = eligible_task_ids(a.tau_root, a.split)
    elif a.split == "test":
        tasks = list(DEFAULT_TEST_TASKS)
    else:
        ap.error("provide either --tasks or --tau-root for train split")

    res = build_grid(models, configs=configs, conds=conds, tasks=tasks, reps=a.reps, resume_paths=a.resume_from,
                     split=a.split)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for job in res["jobs"]:
            f.write(json.dumps(job) + "\n")

    print(
        f"{len(models)} models x {len(configs)} configs x {len(conds)} conditions "
        f"x {len(tasks)} tasks x {a.reps} reps = {res['total_grid']} total"
    )
    print(f"skipped {res['total_skipped']} completed jobs; {res['total_todo']} conversations to run (wrote {out})")
    for m, info in res["per_model"].items():
        line = f"  {m}: {info['todo']}/{info['total']} to run (skipped {info['skipped']})"
        if info["avg_agent_calls"] is not None:
            line += (
                f" | est calls/conv: agent={info['avg_agent_calls']:.2f}, user={info['avg_user_calls']:.2f}"
                f" -> est total: agent={info['est_agent_calls']:.0f}, user={info['est_user_calls']:.0f}"
            )
        print(line)
    print("by config:")
    for cfg in configs:
        info = res["per_config"][cfg]
        print(f"  {cfg}: {info['todo']}/{info['total']} to run (skipped {info['skipped']})")
    if res["overall_avg_agent_calls"] is not None:
        est_ag = sum(v["est_agent_calls"] for v in res["per_model"].values() if v["est_agent_calls"] is not None)
        est_us = sum(v["est_user_calls"] for v in res["per_model"].values() if v["est_user_calls"] is not None)
        print(
            f"overall avg calls/conv: agent={res['overall_avg_agent_calls']:.2f}, "
            f"user={res['overall_avg_user_calls']:.2f}, note={res['overall_avg_note_calls']:.2f}"
        )
        print(f"estimated total calls across pending runs: agent={est_ag:.0f}, user={est_us:.0f}")


if __name__ == "__main__":
    main()
