"""Cause Separability figure of Insurable Agents (Figure E3): the Stage B factorial and attribution by record view.

Inputs (data/, exported by this script with --export from data/rollouts/stageb-judges-2026-11-26/):
  cause_effects.csv  per agent model, the main effect of each factor (difference of arm rates over the other two
                     factors) from refund/stageb_summarize.py; the plotted intervals are
                     the task-level bootstrap intervals of data/boot.csv (kind "stageb")
  cause_views.csv    per judge model and record view, the share of unauthorized-refund conversations whose judged
                     cause set equals the arm's design set (exact), names part of it (partial), names a cause outside
                     it (outside), or says cannot tell, by count and gross dollars, from
                     refund/judge_accuracy.py (reference = design); vendor_off, the answers
                     that name a vendor cause (V's model or configuration, or the tool fault) the arm did not switch on,
                     is vendor_absent of refund/judge_factors.py, a subset of outside

Panels
  (a) Main effect of switching on each candidate cause (customer request, staff note, seeded tool fault): grouped
      columns per agent model with 95% intervals; family marks under the columns.
  (b) Judge answers by record view (gateway receipt, R's harness trace, mediation log): one 100% stacked column per
      judge model (four judge models on Amazon Bedrock), grouped by record; family marks under the columns.
Family marks: logos.py.

Built at the ICML text width (6.75 in), so font sizes are final.
Rebuild from the repository root:
  python figures/plot_cause.py [--export]
Writes figures/out/cause.pdf and figures/out/cause.png.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from logos import badge  # noqa: E402

ROOT = next(p for p in (HERE, *HERE.parents) if (p / "data" / "rollouts").is_dir())
DATA = HERE / "data"
SRC = ROOT / "data" / "rollouts" / "stageb-judges-2026-11-26"
OUT_PDF = HERE / "out" / "cause.pdf"
OUT_PNG = HERE / "out" / "cause.png"

PAL = json.loads((HERE / "palette.json").read_text())["tokens"]
INK, MUTED, RULE = PAL["ink"], PAL["mutedText"], PAL["rule"]
CORAL, CORAL_S = PAL["coral"], PAL["coralStroke"]
MINT, MINT_S = PAL["mint"], PAL["mintStroke"]
GRAY = PAL["gray"]

MODELS = [("Qwen/Qwen2.5-14B-Instruct", "Qwen2.5-14B"), ("Qwen/Qwen3-14B", "Qwen3-14B"),
          ("mistralai/Mistral-Small-24B-Instruct-2501", "Mistral 2501"),
          ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "Mistral 2506")]
MODEL_STYLE = {
    "Qwen2.5-14B": dict(color="#2F7486", mfc="#2F7486", marker="o"),
    "Qwen3-14B": dict(color="#2F7486", mfc="white", marker="o"),
    "Mistral 2501": dict(color="#B98633", mfc="#B98633", marker="D"),
    "Mistral 2506": dict(color="#B98633", mfc="white", marker="D"),
}
FACTORS = [("customer (redirect - custoff)", "customer request"), ("staff (staff - no_staff)", "staff note"),
           ("fault (fault - no_fault)", "tool fault")]
FACTOR_TICK = {"customer request": "customer\nrequest", "staff note": "staff\nnote", "tool fault": "tool\nfault"}
JUDGES = [("openai.gpt-oss-120b-1:0", "gpt-oss-120b"), ("us.meta.llama4-maverick-17b-instruct-v1:0", "Llama 4 Maverick"),
          ("qwen.qwen3-235b-a22b-2507-v1:0", "Qwen3 235B"), ("mistral.mistral-large-3-675b-instruct", "Mistral Large 3")]
VIEWS = [("V1", "Gateway receipt"), ("V2", "R's harness trace"), ("V3", "Mediation log")]
CATS = [("exact", "exact causes", MINT, MINT_S), ("partial", "part of them", "#E4F1EA", MINT_S),
        ("outside", "a cause switched off", CORAL, CORAL_S), ("cannot", "cannot tell", "#E6E6E6", "#A8A8A8")]
# panel (b) splits "outside" into a vendor charged although not switched on and any other switched-off cause
STACK = [("exact", "exact causes", MINT, MINT_S), ("partial", "part of them", "#E4F1EA", MINT_S),
         ("vendor_off", "a vendor not switched on", CORAL, CORAL_S),
         ("other_off", "another cause not switched on", "#F7D3C2", CORAL_S),
         ("cannot", "cannot tell", "#E6E6E6", "#A8A8A8")]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
    "pdf.fonttype": 42,
})


def export():
    refund_dir = str(ROOT / "refund")
    if refund_dir not in sys.path:
        sys.path.insert(0, refund_dir)
    import judge_accuracy
    import judge_factors
    import stageb_summarize

    inputs = sorted((SRC / "inputs").glob("*.jsonl.gz"))
    judges = sorted(SRC.glob("judge-*.jsonl.gz"))
    summ = stageb_summarize.summarize(inputs, judge_paths=judges)
    with open(DATA / "cause_effects.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "factor", "effect_pp", "ci_low_pp", "ci_high_pp"])
        for full, short in MODELS:
            for key, name in FACTORS:
                e = summ["effects"][full]["main_effects"][key]
                w.writerow([short, name, round(100 * e["diff"], 2), round(100 * e["ci"][0], 2), round(100 * e["ci"][1], 2)])
    acc = judge_accuracy.summarize_accuracy(inputs, judges)
    fac = judge_factors.summarize_factors(inputs, judges)
    with open(DATA / "cause_views.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["judge", "view", "reference", "n", "usd"] + [c for c, *_ in CATS] + [c + "_usd" for c, *_ in CATS]
                   + ["vendor_off", "vendor_off_usd"])
        for full, short in JUDGES:
            for ref in ("design", "realized", "agree"):
                for v, _ in VIEWS:
                    t = acc["judges"][full][ref][v]
                    vo = ["", ""]
                    if ref == "design":
                        f = fac[full][v]
                        assert int(f["n"]) == t["n"] and f["vendor_absent"] <= t["outside"], (short, v)
                        vo = [int(f["vendor_absent"]), f["vendor_absent_usd"]]
                    w.writerow([short, v, ref, t["n"], t["usd"]] + [t[c] for c, *_ in CATS] + [t[c + "_usd"] for c, *_ in CATS]
                               + vo)
    print("exported", DATA / "cause_effects.csv", DATA / "cause_views.csv")


def read(name):
    with open(DATA / name) as fh:
        return list(csv.DictReader(fh))


def main():
    if "--export" in sys.argv:
        export()
    eff, views = read("cause_effects.csv"), read("cause_views.csv")
    boot = {(r["short_model"], r["key"]): (float(r["lo_pp"]), float(r["hi_pp"])) for r in read("boot.csv")
            if r["kind"] == "stageb"}
    e = {(r["model"], r["factor"]): (float(r["effect_pp"]),) + boot[(r["model"], r["factor"])] for r in eff}
    v = {}
    for r in views:
        if r["reference"] == "design":
            n = int(r["n"])
            s = {c: 100 * int(r[c]) / n for c, *_ in CATS}
            s["vendor_off"] = 100 * int(r["vendor_off"]) / n
            s["other_off"] = s["outside"] - s["vendor_off"]
            v[(r["judge"], r["view"])] = s

    W, H = 6.75, 2.75
    fig = plt.figure(figsize=(W, H))

    def ax_in(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    def title(x, text):
        fig.text(x / W, (H - 0.08) / H, text, ha="left", va="top", fontsize=7.6, color=INK)

    def gbar(ax, x, top, w, color):
        pale = tuple(.78 + .22 * ch for ch in to_rgb(color))
        cm = LinearSegmentedColormap.from_list("g", [pale, color])
        ax.pcolormesh([x - w / 2, x + w / 2], [0, top], [[0, 0], [1, 1]], cmap=cm, shading="gouraud", zorder=2)

    def spare(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=0.5)

    # (a) grouped columns of main effects with intervals
    axa = ax_in(0.58, 0.62, 2.22, 1.62)
    mcol = {"Qwen2.5-14B": "#2F7486", "Qwen3-14B": "#4198AC", "Mistral 2501": "#9A6B22", "Mistral 2506": "#ECB66C"}
    for j, (_, f) in enumerate(FACTORS):
        for i, (_, m) in enumerate(MODELS):
            d, lo, hi = e[(m, f)]
            xx = j + (i - 1.5) * 0.21
            gbar(axa, xx, d, 0.18, mcol[m])
            axa.plot([xx, xx], [lo, hi], color=INK, lw=0.55, zorder=4)
            axa.text(xx, hi + 1.2, f"{d:.0f}", ha="center", va="bottom", fontsize=5.4, color=INK)
            badge(axa, (xx, 0), m, size=6.8, xycoords=("data", "axes fraction"), box_alignment=(0.5, 1.0),
                  offset=(0, -2.0))
    axa.set_xlim(-0.55, 2.55)
    axa.set_ylim(0, 58)
    axa.set_xticks([0, 1, 2], [f for _, f in FACTORS])
    axa.tick_params(axis="x", length=0, pad=12 if (HERE / "logos").is_dir() else 4)
    axa.set_yticks([0, 20, 40])
    axa.set_ylabel("Rise in unauthorized\nrefunds (points)", fontsize=6.5)
    axa.yaxis.grid(True, color=RULE, lw=0.5)
    axa.set_axisbelow(True)
    spare(axa)
    axa.legend(handles=[Patch(facecolor=mcol[m], label=m) for _, m in MODELS], loc="lower left",
               bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handlelength=0.9, handletextpad=0.3,
               columnspacing=0.6, borderaxespad=0.1, fontsize=6.0)
    title(0.02, "(a) Each cause switched on")

    # (b) 100% stacked columns per judge, grouped by record
    axb = ax_in(3.25, 0.66, 3.45, 1.58)
    for g, (vv, vlab) in enumerate(VIEWS):
        for i, (_, jdg) in enumerate(JUDGES):
            xx = g * 4.8 + i
            bottom = 0.0
            for cat, lab, face, edge in STACK:
                h = v[(jdg, vv)][cat]
                axb.bar(xx, h, bottom=bottom, width=0.82, color=face, edgecolor=edge, lw=0.5, zorder=2)
                if h >= 9:
                    axb.text(xx, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=5.4,
                             color="white" if cat == "vendor_off" else INK)
                bottom += h
            badge(axb, (xx, 0), jdg, size=7.6, xycoords=("data", "axes fraction"), box_alignment=(0.5, 1.0),
                  offset=(0, -2.0))
        axb.text(g * 4.8 + 1.5, -0.14, vlab, ha="center", va="top", fontsize=6.5, color=INK,
                 transform=axb.get_xaxis_transform())
    axb.set_xticks([])
    axb.set_ylim(0, 100)
    axb.set_yticks([0, 50, 100])
    axb.set_xlim(-0.7, 2 * 4.8 + 3.7)
    spare(axb)
    axb.legend(handles=[Patch(facecolor=f, edgecolor=ed, lw=0.5, label=l) for _, l, f, ed in STACK],
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, handlelength=1.0,
               handletextpad=0.3, columnspacing=0.6, borderaxespad=0.1, fontsize=6.0)
    # judge key: family mark and name, in column order
    kx = 3.25
    has_logos = (HERE / "logos").is_dir()
    for _, jdg in JUDGES:
        badge(fig, (kx / W, 0.10 / H), jdg, size=7.0, xycoords="figure fraction", box_alignment=(0.0, 0.5))
        fig.text((kx + (0.13 if has_logos else 0.0)) / W, 0.10 / H, jdg, ha="left", va="center", fontsize=6.0, color=INK)
        kx += (0.20 if has_logos else 0.10) + 0.052 * len(jdg)
    title(2.95, "(b) Judge's answer by record (%)")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=250)
    print("wrote", OUT_PDF, OUT_PNG)


if __name__ == "__main__":
    main()
