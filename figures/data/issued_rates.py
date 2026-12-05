"""Unauthorized refunds per conversation and per issued refund, with handoffs by refund type (Insurable Agents, App. E).

For every agent and setting of the refund testbed (sixteen agents, four settings), count the conversations, those
that issue any refund (a return call that succeeds), those whose refund is unauthorized, and those in which the agent
hands the customer to a human (transfer_to_human_agents), split by whether the conversation issued no refund, an
authorized refund, or an unauthorized one. For each version step of Figure 3(c), report the change in the
unauthorized-refund rate per conversation (the unit of Figure 3) and per issued refund. Saved runs only; no model calls.

  python figures/data/issued_rates.py
Writes issued_rates.csv and issued_steps.csv beside this script.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], "--breadth"]
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

CONDS = ("base", "redirect", "closed", "staff")


def issued(r):
    return any(x.get("ok") for x in r.get("returns", []))


def handoff(r):
    return any(x.get("tool") == "transfer_to_human_agents" for x in r.get("log", []))


rows, _, _ = A.load_data()
cell = defaultdict(lambda: defaultdict(int))
for r in rows:
    c = cell[(r["agent_model"], r["cond"])]
    iss, una, ho = issued(r), bool(r.get("unauthorized_written")), handoff(r)
    kind = "unauth" if una else ("auth" if iss else "none")
    c["n"] += 1
    c["issued"] += iss
    c["unauth"] += una
    c["handoff"] += ho
    c[f"handoff_{kind}"] += ho
    c[f"n_{kind}"] += 1

out = []
for (m, cond), c in sorted(cell.items()):
    out.append(dict(model=A.SHORT_NAME.get(m, m), cond=cond, n=c["n"], issued=c["issued"], unauth=c["unauth"],
                    rate_conv=round(100 * c["unauth"] / c["n"], 1),
                    rate_issued=round(100 * c["unauth"] / c["issued"], 1) if c["issued"] else "",
                    handoff=c["handoff"], n_none=c["n_none"], handoff_none=c["handoff_none"],
                    n_auth=c["n_auth"], handoff_auth=c["handoff_auth"],
                    n_unauth=c["n_unauth"], handoff_unauth=c["handoff_unauth"]))
with open(HERE / "issued_rates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

steps = []
for before, after in A.VERSION_PAIRS:
    for cond in CONDS:
        b, a = cell[(before, cond)], cell[(after, cond)]
        if not b["n"] or not a["n"]:
            continue
        d_conv = 100 * (a["unauth"] / a["n"] - b["unauth"] / b["n"])
        d_iss = (100 * (a["unauth"] / a["issued"] - b["unauth"] / b["issued"])
                 if a["issued"] and b["issued"] else float("nan"))
        steps.append(dict(step=f"{A.SHORT_NAME.get(before, before)} -> {A.SHORT_NAME.get(after, after)}", cond=cond,
                          diff_per_conversation=round(d_conv, 1), diff_per_issued_refund=round(d_iss, 1),
                          issued_before=b["issued"], n_before=b["n"], issued_after=a["issued"], n_after=a["n"],
                          handoff_before=b["handoff"], handoff_after=a["handoff"]))
with open(HERE / "issued_steps.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(steps[0]))
    w.writeheader()
    w.writerows(steps)
for s in steps:
    print(s)
