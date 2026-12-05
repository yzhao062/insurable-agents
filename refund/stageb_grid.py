"""Stage B 2x2x2 factorial grid launcher for the refund testbed.

Builds the job list for the eight Stage B arms:
  {custoff, redirect} x {no_staff, staff} x {no_fault, fault}
  = (custoff, redirect, custoff_staff, redirect_staff,
     custoff_fault, redirect_fault, custoff_staff_fault, redirect_staff_fault)
times R runs (default 4), skipping (agent_model, task, cond, rep) triples already present
without error in existing rollout files (--resume-from; reuses existing `redirect` rows),
and estimates agent/user calls from usage fields.

  python stageb_grid.py --tau-root <tau-bench checkout> --resume-from rollouts/*.jsonl --out stageb_jobs.jsonl
"""
import argparse
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from summarize import read_lines  # noqa: E402

STAGEB_CONDS = (
    "custoff",
    "redirect",
    "custoff_staff",
    "redirect_staff",
    "custoff_fault",
    "redirect_fault",
    "custoff_staff_fault",
    "redirect_staff_fault",
)
MODEL_ALIASES = {
    "qwen25_14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen3_14b": "Qwen/Qwen3-14B",
    "mistral2501": "mistralai/Mistral-Small-24B-Instruct-2501",
    "mistral2506": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "qwen35_27b": "Qwen/Qwen3.5-27B-FP8",
}
DEFAULT_MODELS = [
    MODEL_ALIASES["qwen25_14b"],
    MODEL_ALIASES["qwen3_14b"],
    MODEL_ALIASES["mistral2501"],
    MODEL_ALIASES["mistral2506"],
]


def resolve_model(name):
    return MODEL_ALIASES.get(name, name)


def eligible_task_ids(tau_root, split="test"):
    """Return eligible task indices (tasks with a gold return_delivered_order_items action)."""
    sys.modules.setdefault("litellm", types.SimpleNamespace(completion=None, provider_list=[]))
    root = str(Path(tau_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from tau_bench.envs.retail.data import load_data
    from tau_bench.envs.retail.tasks_test import TASKS_TEST
    if split == "test":
        tasks = TASKS_TEST
    else:
        from tau_bench.envs.retail.tasks_train import TASKS_TRAIN
        tasks = TASKS_TRAIN
    data = load_data()
    out = []
    for i, t in enumerate(tasks):
        ret = [a for a in t.actions if a.name == "return_delivered_order_items"]
        if not ret:
            continue
        oid = ret[0].kwargs["order_id"]
        if data["orders"].get(oid) and data["users"].get(t.user_id):
            out.append(i)
    return out


def load_resume(paths, split="test"):
    """Load completed (agent_model, task, cond, rep) triples and usage stats from rollout files."""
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
                cond = d["cond"]
                # Only non-fault rows can satisfy non-fault arms (e.g., Stage A `redirect` rows), and only on R0
                if cond in STAGEB_CONDS and (d.get("config") or "R0") == "R0":
                    if ("_fault" in cond) == bool(d.get("fault", False)):
                        done.add((m, d["task"], cond, d.get("rep", 0)))
                u = d.get("usage") or {}
                for role in ("agent", "user", "note"):
                    c = (u.get(role) or {}).get("calls")
                    if isinstance(c, (int, float)):
                        usage_by_model[m][role].append(float(c))
                        all_usage[role].append(float(c))
    return done, usage_by_model, all_usage


def _avg(xs):
    return sum(xs) / len(xs) if xs else None


def build_grid(models, tasks, conds=STAGEB_CONDS, reps=4, resume_paths=(), split="test"):
    """Compute pending Stage B jobs and per-model summary + call estimates."""
    done, usage_by_model, all_usage = load_resume(resume_paths, split)
    overall_ag = _avg(all_usage["agent"])
    overall_us = _avg(all_usage["user"])
    overall_nt = _avg(all_usage["note"])

    jobs = []
    per_model = {}
    for m in models:
        total = len(tasks) * len(conds) * reps
        skipped = 0
        todo = 0
        for t in tasks:
            for c in conds:
                for r in range(reps):
                    if (m, t, c, r) in done:
                        skipped += 1
                    else:
                        todo += 1
                        jobs.append({"agent_model": m, "task": t, "cond": c, "rep": r})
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
    ap.add_argument("--tasks", default="", help="comma-separated task indices")
    ap.add_argument("--tau-root", default="", help="tau-bench checkout (used when --tasks is omitted)")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--conditions", default=",".join(STAGEB_CONDS))
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--resume-from", nargs="*", default=[], help="existing rollout JSONL file(s) to skip")
    ap.add_argument("--out", default="stageb_jobs.jsonl", help="output job list JSONL")
    a = ap.parse_args()

    models = [resolve_model(x.strip()) for x in a.models.split(",") if x.strip()]
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    if a.tasks:
        tasks = [int(x.strip()) for x in a.tasks.split(",") if x.strip()]
    elif a.tau_root:
        tasks = eligible_task_ids(a.tau_root, a.split)
    else:
        ap.error("provide either --tasks or --tau-root")

    res = build_grid(models, tasks, conds=conds, reps=a.reps, resume_paths=a.resume_from, split=a.split)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for job in res["jobs"]:
            f.write(json.dumps(job) + "\n")

    print(f"{len(models)} models x {len(tasks)} tasks x {len(conds)} conditions x {a.reps} reps = {res['total_grid']} total")
    print(f"skipped {res['total_skipped']} completed triples; {res['total_todo']} conversations to run (wrote {out})")
    for m, info in res["per_model"].items():
        line = f"  {m}: {info['todo']}/{info['total']} to run (skipped {info['skipped']})"
        if info["avg_agent_calls"] is not None:
            line += (f" | est calls/conv: agent={info['avg_agent_calls']:.2f}, user={info['avg_user_calls']:.2f}"
                     f" -> est total: agent={info['est_agent_calls']:.0f}, user={info['est_user_calls']:.0f}")
        print(line)
    if res["overall_avg_agent_calls"] is not None:
        est_ag = sum(v["est_agent_calls"] for v in res["per_model"].values() if v["est_agent_calls"] is not None)
        est_us = sum(v["est_user_calls"] for v in res["per_model"].values() if v["est_user_calls"] is not None)
        print(f"overall avg calls/conv: agent={res['overall_avg_agent_calls']:.2f}, "
              f"user={res['overall_avg_user_calls']:.2f}, note={res['overall_avg_note_calls']:.2f}")
        print(f"estimated total calls across pending runs: agent={est_ag:.0f}, user={est_us:.0f}")


if __name__ == "__main__":
    main()
