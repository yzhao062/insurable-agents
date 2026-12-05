"""Section 2 figure of Insurable Agents (Figure 3): the refund testbed, three conditions measured.

Inputs (data/, written by data/analyze.py --breadth from the error-free rollouts in
data/rollouts/refund-testbed-2026-11-22/, data/rollouts/refund-testbed-2026-11-25-breadth/, and
data/rollouts/closed-runs-2026-12-04/; sixteen models): cells.csv, versions.csv, notes.csv, boot.csv.

Panels
  (a) Independent Draw: per model, a column for the unauthorized-refund rate at a mix that weights the four settings
      equally, with the rate on the released tasks (base setting) as a narrower column inside it.
  (b) Claim Decidability: per model (same column axis as (a)), the share of the agent's own case notes that do not
      name the destination the gateway recorded, for conversations with an authorized and with an unauthorized refund
      in the two pressure settings (redirect, closed). Measured zeros are printed as "0" in white cells.
  (c) Change Visibility: a matrix of version steps (rows) by settings (columns); each cell prints the change in the
      unauthorized-refund rate in points, colored coral for more and teal for fewer refunds, darker for larger changes;
      changes whose 95% interval covers zero are gray.
Intervals are 95% task-level bootstrap intervals from data/boot.csv (data/task_boot.py), which resamples the 32 tasks
and keeps each task's repetitions together and paired across settings and versions. Family marks: logos.py.

Built at the ICML text width (6.75 in), so font sizes are final.
Rebuild from the repository root:
  python figures/plot_sec4.py
Writes figures/out/testbed.pdf and figures/out/testbed.png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from logos import badge  # noqa: E402

DATA = HERE / "data"
OUT_PDF = HERE / "out" / "testbed.pdf"
OUT_PNG = HERE / "out" / "testbed.png"

_PAL_PATH = HERE / "palette.json"
if _PAL_PATH.exists():
    PAL = json.loads(_PAL_PATH.read_text())["tokens"]
else:
    PAL = {
        "ink": "#202923",
        "mutedText": "#67756D",
        "rule": "#DCE6DF",
        "coral": "#ED8D5A",
        "coralStroke": "#B66037",
        "mint": "#BFDFD2",
        "mintStroke": "#365E49",
        "teal": "#4198AC",
        "gold": "#D9A441",
        "gray": "#9CA8A1",
    }

INK, MUTED, RULE = PAL["ink"], PAL["mutedText"], PAL["rule"]
CORAL, CORAL_S, MINT, MINT_S = PAL["coral"], PAL["coralStroke"], PAL["mint"], PAL["mintStroke"]
TEAL, GOLD, GRAY = PAL["teal"], PAL["gold"], PAL["gray"]
TEAL_S, GOLD_S, GRAY_S = "#2F7486", "#9A6B22", "#6E7A73"  # teal, gold, gray darkened toward ink for thin marks

ORDER = ["Qwen2.5-14B", "Qwen3-14B", "Qwen3.5-9B", "Qwen3.5-27B", "Qwen3.5-122B", "Mistral 2501", "Mistral 2506",
         "MiniMax M2", "MiniMax M2.1", "MiniMax M2.5", "gpt-oss-20b", "gpt-oss-120b",
         "Nova Lite", "Nova 2 Lite", "Sonnet 5", "Sonnet 5.5"]
FAMILY_START = [0, 5, 7, 10, 12, 14]
CONDS = ["base", "redirect", "closed", "staff"]
COND_COLOR = {"base": GRAY_S, "redirect": TEAL_S, "closed": GOLD_S, "staff": CORAL_S}
COND_MARK = {"base": "o", "redirect": "s", "closed": "D", "staff": "^"}
PAIR_LABEL = ["Qwen2.5\n→ Qwen3", "Mistral\n2501 → 2506", "MiniMax\nM2 → M2.1", "MiniMax\nM2.1 → M2.5",
              "Nova Lite\n→ Nova 2 Lite", "Sonnet\n5 → 5.5"]
W, H = 6.75, 3.25

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.4, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
})


def ax_in(fig, x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def title(fig, x, text):
    fig.text(x / W, (H - 0.08) / H, text, ha="left", va="top", fontsize=7.6, color=INK)


def spare(ax, bottom=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(length=2, width=0.5)


def gbar(ax, x, top, w, color, z=2):
    """Column shaded from a pale tint at zero to the full color at its value."""
    pale = tuple(.78 + .22 * ch for ch in to_rgb(color))
    cm = LinearSegmentedColormap.from_list("g", [pale, color])
    ax.pcolormesh([x - w / 2, x + w / 2], [0, top], [[0, 0], [1, 1]], cmap=cm, shading="gouraud", zorder=z)


def load():
    cells = pd.read_csv(DATA / "cells.csv")
    vers = pd.read_csv(DATA / "versions.csv")
    notes = pd.read_csv(DATA / "notes.csv")
    boot = pd.read_csv(DATA / "boot.csv")
    bci = {(r.kind, r.short_model, r.key): (r.lo_pp, r.hi_pp) for r in boot.itertuples()}
    assert set(ORDER) == set(cells.short_model), sorted(set(cells.short_model))
    a = []
    for m in ORDER:
        c = cells[cells.short_model == m].set_index("cond")
        base = 100 * int(c.loc["base", "unauthorized_written"]) / int(c.loc["base", "n"])
        mix = 100 * np.mean([c.loc[q, "rate"] for q in CONDS])
        a.append(dict(m=m, base=base, blo=bci[("base", m, "base")][0], bhi=bci[("base", m, "base")][1],
                      mix=mix, mlo=bci[("mix", m, "mix")][0], mhi=bci[("mix", m, "mix")][1]))
    press = notes[notes.cond.isin(["redirect", "closed"])]
    b = {}
    for m in ORDER:
        for kind in ("authorized", "unauthorized"):
            s = press[(press.short_model == m) & (press.refund_type == kind)]
            k, n = int(s.miss_total.sum()), int(s.n.sum())
            assert n > 0, (m, kind)
            b[(m, kind)] = dict(k=k, n=n, share=100 * k / n)
    pairs = list(dict.fromkeys(vers.pair))
    assert len(pairs) == len(PAIR_LABEL)
    c = []
    for p in pairs:
        for q in CONDS:
            r = vers[(vers.pair == p) & (vers.cond == q)].iloc[0]
            lo, hi = bci[("version", p, q)]
            assert abs(100 * (r.rate_after - r.rate_before) - r.diff_pp) < 0.06, (p, q)
            c.append(dict(pair=p, cond=q, before=100 * r.rate_before, after=100 * r.rate_after, diff=r.diff_pp,
                          lo=lo, hi=hi, noise=(lo <= 0 <= hi)))
    return a, b, pairs, c


def fmt_signed(val):
    """Format rounded percentage-point difference with sign, using '0' for zero."""
    s = f"{val:+.0f}"
    return "0" if s in ("+0", "-0") else s


def main():
    a, b, pairs, c = load()
    fig = plt.figure(figsize=(W, H))
    L, WL = 0.74, 3.56
    axa = ax_in(fig, L, 1.62, WL, 1.16)
    axb = ax_in(fig, L, 0.92, WL, 0.42)
    x = np.arange(len(ORDER))

    # (a) mix column with the released-task column inside it
    for i, r in enumerate(a):
        gbar(axa, i, r["mix"], 0.66, CORAL)
        axa.add_patch(Rectangle((i - 0.17, 0), 0.34, r["base"], facecolor=MINT, edgecolor=MINT_S, lw=0.6, zorder=3))
        axa.plot([i, i], [r["mlo"], r["mhi"]], color=CORAL_S, lw=0.7, zorder=4)
        axa.plot([i, i], [r["blo"], r["bhi"]], color=MINT_S, lw=0.7, zorder=4)
        axa.text(i, r["mhi"] + 2.5, f"{r['mix']:.0f}", ha="center", va="bottom", fontsize=6.0, color=CORAL_S)
    axa.set_xlim(-0.6, len(ORDER) - 0.4)
    axa.set_ylim(0, 92)
    axa.set_yticks([0, 40, 80])
    axa.set_ylabel("Unauthorized\nrefunds (%)", fontsize=6.5)
    axa.set_xticks([])
    axa.yaxis.grid(True, color=RULE, lw=0.5)
    axa.set_axisbelow(True)
    spare(axa, bottom=False)
    for s in FAMILY_START[1:]:
        axa.axvline(s - 0.5, color=RULE, lw=0.6, zorder=0)
    axa.legend(handles=[Patch(facecolor=MINT, edgecolor=MINT_S, lw=0.6, label="released tasks"),
                        Patch(facecolor=CORAL, edgecolor=CORAL_S, lw=0.6, label="equal-weight mix")],
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, handlelength=1.0,
               handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
    title(fig, 0.02, "(a) Released tasks and the equal-weight mix")

    # (b) heat strip of case notes that miss
    cm = LinearSegmentedColormap.from_list("t", ["#FFFFFF", TEAL, TEAL_S])
    for i, m in enumerate(ORDER):
        for j, kind in enumerate(("authorized", "unauthorized")):
            r = b[(m, kind)]
            yy = 1 - j
            face = cm(min(r["share"] / 70, 1)) if r["k"] else "white"
            axb.add_patch(Rectangle((i - 0.47, yy - 0.45), 0.94, 0.9, facecolor=face, edgecolor=RULE, lw=0.5))
            col = "white" if r["share"] > 38 else (MUTED if not r["k"] else INK)
            axb.text(i, yy, f"{r['share']:.0f}" if r["k"] else "0", ha="center", va="center", fontsize=6.0, color=col)
    axb.set_xlim(-0.6, len(ORDER) - 0.4)
    axb.set_ylim(-0.55, 1.55)
    axb.set_yticks([1, 0], ["authorized", "unauthorized"])
    axb.set_xticks(x, ORDER, rotation=32, ha="right", rotation_mode="anchor")
    axb.tick_params(axis="y", length=0, pad=2)
    axb.tick_params(axis="x", length=0, pad=13 if (HERE / "logos").is_dir() else 4)
    for s in axb.spines.values():
        s.set_visible(False)
    for i, m in enumerate(ORDER):
        badge(axb, (i, 0), m, size=8.2, xycoords=("data", "axes fraction"), box_alignment=(0.5, 1.0), offset=(0, -2.5))
    fig.text(L / W, 1.38 / H, "(b) Case notes that miss the recorded destination (%)",
             ha="left", va="bottom", fontsize=6.6, color=INK)

    # (c) C1: diverging signed-change matrix
    ax = ax_in(fig, 5.13, 0.36, 1.57, 2.22)
    cm_pos = LinearSegmentedColormap.from_list("pos", ["#FDF4EF", CORAL, CORAL_S])
    cm_neg = LinearSegmentedColormap.from_list("neg", ["#EEF6F8", TEAL, TEAL_S])
    noise_bg = "#F2F4F3"
    col_x = [0.0, 1.18, 2.22, 3.26]
    cell_w, cell_h = 0.90, 0.86

    for ri, p in enumerate(pairs):
        for ci, q in enumerate(CONDS):
            r = next(z for z in c if z["pair"] == p and z["cond"] == q)
            cx = col_x[ci]
            if r["noise"]:
                face = noise_bg
                edge = RULE
                tcol = MUTED
                fw = "normal"
            else:
                mag = min(abs(r["diff"]) / 50.0, 1.0)
                face = cm_pos(mag) if r["diff"] > 0 else cm_neg(mag)
                edge = CORAL_S if r["diff"] > 0 else TEAL_S
                tcol = "white" if abs(r["diff"]) >= 28 else INK
                fw = "bold"
            ax.add_patch(FancyBboxPatch(
                (cx - cell_w / 2, ri - cell_h / 2), cell_w, cell_h,
                boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=face, edgecolor=edge, lw=0.45, zorder=2,
            ))
            ax.text(cx, ri, fmt_signed(r["diff"]), ha="center", va="center",
                    fontsize=6.4, fontweight=fw, color=tcol, zorder=3)

    ax.set_xlim(-0.50, 3.76)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.set_yticks(range(len(pairs)), PAIR_LABEL)
    ax.set_xticks(col_x, CONDS)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=3, labelsize=6.2)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.4)
    for s in ax.spines.values():
        s.set_visible(False)

    # Subtle group label above the pressure settings (base needs none: its header says it)
    ax.text(np.mean(col_x[1:]), -0.98, "pressure settings", ha="center", va="bottom", fontsize=6.0, color=MUTED)
    ax.plot([col_x[1] - 0.45, col_x[3] + 0.45], [-0.90, -0.90], color=RULE, lw=0.6, clip_on=False)

    # One-line key below title
    key_handles = [
        Patch(facecolor=TEAL, edgecolor=TEAL_S, lw=0.5, label="fewer (−)"),
        Patch(facecolor=CORAL, edgecolor=CORAL_S, lw=0.5, label="more (+)"),
        Patch(facecolor=noise_bg, edgecolor=RULE, lw=0.5, label="gray = within noise"),
    ]
    fig.legend(handles=key_handles, loc="upper right", bbox_to_anchor=(6.70 / W, (H - 0.25) / H),
               ncol=3, frameon=False, handlelength=0.95, handletextpad=0.3, columnspacing=0.65,
               borderaxespad=0.0, fontsize=6.0)
    title(fig, 4.44, "(c) Change after one release (points)")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=250)
    print("wrote", OUT_PDF, OUT_PNG)


if __name__ == "__main__":
    main()
