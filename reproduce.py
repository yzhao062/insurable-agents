"""Reproduce all paper tables, intermediate data files, logs, figures, and headline numbers.

Usage:
  python reproduce.py [--skip-figures]
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
DATA = FIGURES / "data"
REFUND = ROOT / "refund"


def run_step(cmd, label):
    print(f"[run] {label}", flush=True)
    proc = subprocess.run(
        [sys.executable, *cmd],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-figures", action="store_true", help="Regenerate CSVs and logs only; skip PDF/PNG plots.")
    args = ap.parse_args()

    sections = []

    # 1. Regenerate figures/data/*.csv
    sections.append(("analyze.py --breadth", run_step([str(DATA / "analyze.py"), "--breadth"], "figures/data/analyze.py --breadth")))
    sections.append(("best_of_k.py", run_step([str(DATA / "best_of_k.py")], "figures/data/best_of_k.py")))
    sections.append(("issued_rates.py", run_step([str(DATA / "issued_rates.py")], "figures/data/issued_rates.py")))
    sections.append(("task_boot.py", run_step([str(DATA / "task_boot.py")], "figures/data/task_boot.py")))

    # Export cause_effects.csv and cause_views.csv from Stage B rollouts and judge files
    export_code = (
        f"import sys; sys.path.insert(0, {str(FIGURES)!r}); "
        "import plot_cause; plot_cause.export()"
    )
    sections.append(("plot_cause.py --export", run_step(["-c", export_code], "figures/plot_cause.py (export CSVs)")))

    # 2. Regenerate figures/comovement_boot.log
    comov_out = run_step([str(REFUND / "comovement_boot.py")], "refund/comovement_boot.py -> figures/comovement_boot.log")
    (FIGURES / "comovement_boot.log").write_text(comov_out, encoding="utf-8")
    sections.append(("comovement_boot.py", comov_out))

    # 3. Generate the four paper figures as PDF and PNG into figures/out/
    if not args.skip_figures:
        sections.append(("plot_sec4.py", run_step([str(FIGURES / "plot_sec4.py")], "figures/plot_sec4.py (Figure 3)")))
        sections.append(("plot_cause.py", run_step([str(FIGURES / "plot_cause.py")], "figures/plot_cause.py (Figure E3)")))
        sections.append(("plot_appendix.py", run_step([str(FIGURES / "plot_appendix.py")], "figures/plot_appendix.py (Figures E1, E2)")))

    # 4. Run additional analysis scripts that report headline numbers on the same rollouts
    sections.append(("vendor_charges.py", run_step([str(REFUND / "vendor_charges.py")], "refund/vendor_charges.py")))
    sections.append(("note_breakdown.py", run_step([str(REFUND / "note_breakdown.py")], "refund/note_breakdown.py")))
    replays = [ROOT / "data" / "rollouts" / p for p in (
        "vllm-replay-2026-11-26/qwen3_14b-cross-from-qwen25.jsonl.gz",
        "vllm-replay-2026-11-26/mistral2506-cross-from-2501.jsonl.gz",
        "closed-runs-2026-12-04/replay-cross-nova-lite-to-nova-2-lite.jsonl.gz",
    )]
    sections.append(("replay_summarize.py (Appendix E replay)",
                     run_step([str(REFUND / "replay_summarize.py"), *map(str, replays)], "refund/replay_summarize.py")))
    sections.append(("refund_numbers.py (Appendix D constructed example)",
                     run_step([str(ROOT / "example" / "refund_numbers.py")], "example/refund_numbers.py")))

    # 5. Print headline numbers reported by the scripts
    print("\n" + "=" * 72)
    print("HEADLINE NUMBERS REPORTED BY SCRIPTS")
    print("=" * 72)
    for title, out in sections:
        print(f"\n--- {title} ---")
        print(out.rstrip())

    print("\n--- cause_effects.csv (Stage B main effects, pp) ---")
    with open(DATA / "cause_effects.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            print(f"  {row['model']:14s} {row['factor']:18s} {float(row['effect_pp']):+6.2f} [{float(row['ci_low_pp']):+6.2f}, {float(row['ci_high_pp']):+6.2f}]")

    print("\n--- cause_views.csv (design reference, count and USD) ---")
    with open(DATA / "cause_views.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["reference"] != "design":
                continue
            n = int(row["n"])
            usd = float(row["usd"])
            ex_pct = 100.0 * int(row["exact"]) / n
            vo_pct = 100.0 * int(row["vendor_off"]) / n
            vo_usd = 100.0 * float(row["vendor_off_usd"]) / usd
            ct_pct = 100.0 * int(row["cannot"]) / n
            print(f"  {row['judge']:16s} {row['view']} n={n}: exact={ex_pct:5.1f}%  vendor_off={vo_pct:5.1f}% (${vo_usd:5.1f}%)  cannot={ct_pct:5.1f}%")


if __name__ == "__main__":
    main()
