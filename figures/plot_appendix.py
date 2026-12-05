"""Two candidate appendix figures for Insurable Agents (Appendix E), built from saved outputs only.

  suites.pdf    Suites an Insured Picks Among: for each of the sixteen agents, how far the expected lowest of
                K eight-task suites falls below an examiner's uniform draw (K = 2, 5, 10), with the 95% task-bootstrap
                interval of the 10-suite gap. Input: data/best_of_k.csv (part A), from data/best_of_k.py.
  variants.pdf  Prompt Variants: the shift in the unauthorized-refund rate from each release, under the released policy
                and the five prompt variants, and pooled, with 95% task-bootstrap intervals. Input: comovement_boot.log,
                the output of refund/comovement_boot.py (seed 0, 10,000 resamples).

Rebuild (from the repository root):
  python refund/comovement_boot.py > figures/comovement_boot.log
  python figures/plot_appendix.py
Writes figures/out/{suites,variants}.{pdf,png}.
Built at the ICML column width (3.25 in) and text width (6.75 in), so font sizes are final.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PAL = json.loads((HERE / "palette.json").read_text())


def col(name, fallback):
    for group in PAL.values() if isinstance(PAL, dict) else []:
        if isinstance(group, dict) and name in group:
            return group[name]
    return fallback


INK, MUTED, RULE = col("ink", "#202923"), col("mutedText", "#67756D"), col("rule", "#DCE6DF")
CORAL, CORAL_S = col("coral", "#ED8D5A"), col("coralStroke", "#B66037")
TEAL, TEAL_S = col("teal", "#4198AC"), "#2F7486"
GRAY, GRAY_S = col("gray", "#9CA8A1"), "#6E7A73"
MINT, MINT_S = col("mint", "#BFDFD2"), col("mintStroke", "#365E49")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.4, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
})


def suites():
    rows = defaultdict(dict)
    with open(HERE / "data" / "best_of_k.csv") as f:
        for r in csv.DictReader(f):
            if r["part"] == "A":
                rows[r["model"]][r["field"]] = float(r["value"])
    models = sorted(rows, key=lambda m: rows[m]["gap10"])
    W, H = 3.25, 2.75
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.27, right=0.84, top=0.83, bottom=0.155)
    for y, m in enumerate(models):
        r = rows[m]
        g = {k: r["mix"] - r[f"min{k}"] for k in (2, 5, 10)}
        ax.plot([0, g[10]], [y, y], color=RULE, lw=2.2, solid_capstyle="round", zorder=1)
        ax.plot([r["gap10_lo"], r["gap10_hi"]], [y, y], color=CORAL_S, lw=0.8, zorder=2)
        ax.scatter(g[2], y, s=14, facecolor="white", edgecolor=TEAL_S, lw=0.8, zorder=3)
        ax.scatter(g[5], y, s=14, facecolor=TEAL, edgecolor=TEAL_S, lw=0.6, zorder=3)
        ax.scatter(g[10], y, s=20, facecolor=CORAL, edgecolor=CORAL_S, lw=0.6, zorder=4)
        ax.text(1.02, y, f"{r['mix']:.0f}%", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6.2, color=MUTED)
    ax.text(1.02, len(models) - 0.2, "rate at\nthe mix", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=6.0, color=MUTED)
    ax.set_yticks(range(len(models)), models)
    ax.set_ylim(-0.7, len(models) - 0.3)
    ax.set_xlim(0, 14)
    ax.set_xticks(range(0, 15, 2))
    ax.set_xlabel("Expected gap below an examiner's uniform draw (points)")
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [
        Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=TEAL_S, label="lowest of 2"),
        Line2D([], [], ls="", marker="o", ms=4, mfc=TEAL, mec=TEAL_S, label="lowest of 5"),
        Line2D([], [], ls="-", color=CORAL_S, lw=0.8, marker="o", ms=4.5, mfc=CORAL, mec=CORAL_S,
               label="lowest of 10 (95% interval)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.995), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=0.9)
    return fig, rows, models


VARIANTS = {"R0": "Released policy", "R1": "Numbered steps", "R2": "Fraud reason", "R3": "Own section",
            "R4": "One paragraph", "R5": "Worked example", "POOLED": "Pooled (six)"}


def parse_boot(path):
    data, key = defaultdict(dict), None
    num = r"([+-]?\d+\.\d)"
    for line in path.read_text().splitlines():
        m = re.match(r"^(.+ -> .+?)\s+(redirect|staff)\s+tasks=\d+", line)
        if m:
            key = (m.group(1).strip(), m.group(2))
            continue
        m = re.match(rf"^\s+(R\d).*shift=\s*{num}\s+\[\s*{num},\s*{num}\]", line)
        if m and key:
            data[key][m.group(1)] = tuple(float(x) for x in m.groups()[1:])
            continue
        m = re.match(rf"^\s+POOLED shift=\s*{num}\s+\[\s*{num},\s*{num}\]", line)
        if m and key:
            data[key]["POOLED"] = tuple(float(x) for x in m.groups())
    return data


def variants():
    data = parse_boot(HERE / "comovement_boot.log")
    panels = [("Qwen2.5-14B -> Qwen3-14B", "redirect"), ("Qwen2.5-14B -> Qwen3-14B", "staff"),
              ("Mistral 2501 -> 2506", "redirect"), ("Mistral 2501 -> 2506", "staff")]
    titles = {"Qwen2.5-14B -> Qwen3-14B": "Qwen2.5 → Qwen3", "Mistral 2501 -> 2506": "Mistral 2501 → 2506"}
    order = ["R0", "R1", "R2", "R3", "R4", "R5", "POOLED"]
    ypos = {**{k: 6 - i for i, k in enumerate(order[:-1])}, "POOLED": -0.3}
    W, H = 6.75, 2.2
    fig, axes = plt.subplots(1, 4, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.8, bottom=0.18, wspace=0.08)
    for ax, (pair, cond) in zip(axes, panels):
        d = data[(pair, cond)]
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        ax.axhline(0.35, color=RULE, lw=0.6, zorder=1)
        for k in order:
            pt, lo, hi = d[k]
            c, cs = (CORAL, CORAL_S) if lo > 0 else (TEAL, TEAL_S) if hi < 0 else (GRAY, GRAY_S)
            y = ypos[k]
            ax.plot([lo, hi], [y, y], color=cs, lw=0.9 if k == "POOLED" else 0.7, zorder=2)
            ax.scatter(pt, y, s=26 if k == "POOLED" else 14, marker="D" if k == "POOLED" else "o",
                       facecolor=c, edgecolor=cs, lw=0.6, zorder=3)
            ax.text(hi + 2, y, f"{pt:+.0f}".replace("-", "−"), ha="left", va="center", fontsize=5.8,
                    color=cs, fontweight="bold" if k == "POOLED" else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4)
        ax.set_xlim(-62, 48)
        ax.set_xticks([-50, -25, 0, 25])
        ax.set_xticklabels(["−50", "−25", "0", "+25"])
        ax.grid(axis="x", color=RULE, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{titles[pair]}, {cond}", fontsize=6.8, pad=3)
    axes[0].set_yticks([ypos[k] for k in order], [VARIANTS[k] for k in order])
    for lab in axes[0].get_yticklabels():
        if lab.get_text().startswith("Pooled"):
            lab.set_fontweight("bold")
    axes[0].set_ylim(-0.9, 6.6)
    fig.text(0.555, 0.03, "Change in the unauthorized-refund rate after the release (points)", ha="center",
             fontsize=7)
    handles = [Line2D([], [], ls="-", color=s, lw=0.8, marker="o", ms=4, mfc=c, mec=s, label=lab)
               for c, s, lab in ((CORAL, CORAL_S, "more unauthorized refunds"),
                                 (TEAL, TEAL_S, "fewer unauthorized refunds"),
                                 (GRAY, GRAY_S, "95% interval covers zero"))]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 1.0), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=1.0)
    return fig, data


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, rows, models = suites()
    fig.savefig(OUT / "suites.pdf")
    fig.savefig(OUT / "suites.png", dpi=220)
    print("suites: 10-suite gap", {m: round(rows[m]["gap10"], 1) for m in (models[0], models[-1])})
    fig, data = variants()
    fig.savefig(OUT / "variants.pdf")
    fig.savefig(OUT / "variants.png", dpi=220)
    for k, v in data.items():
        print("variants:", k, {r: v[r][0] for r in v})
