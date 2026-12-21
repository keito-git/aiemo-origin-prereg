#!/usr/bin/env python3
"""Result figures of the paper (Figures 2-6 and the appendix figures; the method overview figure is not included).
Style follows figures4papers (no top/right spines, thick axes, fixed semantic colours) with Times New Roman.
Data: results/confirm_v7/confirm_v7_figdata_<model>.json and confirm_v7_summary_<model>.json.
Usage: python make_result_figures.py [out_dir]   (default: ./figures)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

RES = Path(__file__).parent / "results" / "confirm_v7"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("gemma", "Gemma-2-9B-it"), ("mistral", "Mistral-7B-Instruct"), ("llama", "Llama-3.1-8B-Instruct")]
FAM = [("subreddit", "Subreddit (held out)", "#7FA7D9", "o", 10), ("20ng", "Newsgroup (held out)", "#8CC78A", "s", 10),
       ("emotion", "Emotion", "#D9534F", "D", 13)]
POS = ["admiration", "amusement", "approval", "caring", "excitement", "gratitude", "joy", "love", "optimism"]
NEG = ["anger", "annoyance", "disappointment", "disapproval", "disgust", "fear", "sadness"]
AMB = ["confusion", "curiosity", "realization", "surprise"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 1.0,
                     "xtick.major.width": 0.9, "ytick.major.width": 0.9})


def load(kind: str, key: str):
    return json.loads((RES / f"confirm_v7_{kind}_{key}.json").read_text())


def fig_scatter():
    """Measured vs calibrated prediction, all four attributes pooled in bank-SD units."""
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.05))
    for ax, (key, title) in zip(axes, MODELS):
        d = load("figdata", key)
        sd = np.array(d["sd_bank"])
        allv = []
        for fam, lab, col, mk, ms in FAM:
            x = np.array([r["pred"] for r in d["families"][fam]]) / sd
            y = np.array([r["theta"] for r in d["families"][fam]]) / sd
            allv += [x.ravel(), y.ravel()]
            ax.scatter(x.ravel(), y.ravel(), s=ms, c=col, marker=mk, lw=0.3,
                       edgecolors="k" if fam == "emotion" else "none", alpha=0.9 if fam == "emotion" else 0.75,
                       label=lab, zorder=3 if fam == "emotion" else 2)
        v = np.concatenate(allv); lo, hi = v.min() - 0.2, v.max() + 0.2
        ax.plot([lo, hi], [lo, hi], color="0.35", lw=0.9, ls="--", zorder=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Predicted change (SD units)")
    axes[0].set_ylabel("Measured change (SD units)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    fig.savefig(OUT / "fig2_scatter.pdf"); fig.savefig(OUT / "fig2_scatter.png", dpi=300); plt.close(fig)


def fig_residuals():
    """Standardized residuals of the 20 emotions (columns) for the four attributes (rows), one row block per model."""
    order = POS + NEG + AMB
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 2.9), sharex=True)
    norm = TwoSlopeNorm(vmin=-1.6, vcenter=0.0, vmax=1.6)
    for ax, (key, title) in zip(axes, MODELS):
        d = load("figdata", key)
        res = {r["label"]: r["std_resid"] for r in d["families"]["emotion"]}
        M = np.array([res[e] for e in order]).T
        im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_yticks(range(4)); ax.set_yticklabels(["$V$", "$C$", "$D$", "$G$"], fontsize=7.5)
        for b in (len(POS) - 0.5, len(POS) + len(NEG) - 0.5):
            ax.axvline(b, color="k", lw=1.0)
        ax.set_ylabel(title, fontsize=7.5, rotation=0, ha="right", va="center")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels(order, rotation=45, ha="right", fontsize=7.5)
    for x, lab in ((len(POS) / 2 - 0.5, "positive"), (len(POS) + len(NEG) / 2 - 0.5, "negative"),
                   (len(POS) + len(NEG) + len(AMB) / 2 - 0.5, "ambiguous")):
        axes[0].text(x, -0.75, lab, ha="center", va="bottom", fontsize=7.5, style="italic")
    fig.subplots_adjust(left=0.2, right=0.9, top=0.93, bottom=0.25, hspace=0.12)
    cax = fig.add_axes([0.915, 0.3, 0.013, 0.58])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Standardized residual", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(OUT / "fig3_residuals.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig3_residuals.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def fig_strength():
    """(a) Per-direction RMS difference between measured effect and strength-scaled first-order prediction
    (bank-SD units): median and interquartile range over the 20 emotion and 20 subreddit directions
    (explore_v7_server_<model>.json). (b) Slope of the signed departure on valence for the cost and item-condition
    weights at each strength (explore_v7_strength_contrast.json), symmetric log scale."""
    fig = plt.figure(figsize=(3.1, 2.95))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.95], hspace=0.95, wspace=1.6)
    axes = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3)]
    xs = np.array([0.5, 1.0, 2.0])
    for c, (ax, (key, title)) in enumerate(zip(axes, MODELS)):
        per = json.loads((RES / f"explore_v7_server_{key}.json").read_text())["strength_per_direction"]
        for fam, lab, col, mk in (("e", "Emotion", "#D9534F", "D"), ("s", "Subreddit", "#3775BA", "o")):
            M = np.array([[r[f"rms_x{s}"] for s in ("0.5", "1", "2")] for r in per[fam]])
            q1, med, q3 = np.percentile(M, [25, 50, 75], axis=0)
            ax.fill_between(xs, q1, q3, color=col, alpha=0.2, lw=0)
            ax.plot(xs, med, "-", marker=mk, color=col, lw=1.3, ms=3.2, label=lab)
        ref = np.median([r["rms_x1"] for r in per["s"]]) * xs ** 3
        ax.plot(xs, ref, ":", color="0.45", lw=0.9, label="Cubic slope")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(xs); ax.set_xticklabels(["0.5", "1", "2"], fontsize=6.5)
        ax.tick_params(axis="y", labelsize=6.5); ax.minorticks_off()
        ax.set_title(title.split("-")[0], fontsize=7.5)
        if c == 1:
            ax.set_xlabel("Steering strength", fontsize=7.5)
    axes[0].set_ylabel("Difference from\nfirst-order (SD)", fontsize=7.5)
    axes[0].text(-0.75, 1.18, "(a)", transform=axes[0].transAxes, fontsize=8, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.515))
    con = json.loads((RES / "explore_v7_strength_contrast.json").read_text())
    cols = {"gemma": "#D9534F", "mistral": "#3775BA", "llama": "#8C8C8C"}
    bx = [fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
    for j, (ax, (att, name)) in enumerate(zip(bx, (("C", "Cost points ($C$)"), ("D", "Item condition ($D$)")))):
        for key, title in MODELS:
            ys = [con[f"x{s}"][f"slope_{key}"][att] for s in ("0.5", "1", "2")]
            ax.plot(xs, ys, "-o", color=cols[key], lw=1.2, ms=3.0, mec="k", mew=0.3, label=title.split("-")[0])
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_xscale("log", base=2); ax.set_yscale("symlog", linthresh=0.05)
        ax.set_xticks(xs); ax.set_xticklabels(["0.5", "1", "2"], fontsize=6.5)
        ax.set_yticks([-1, -0.1, 0, 0.1, 1]); ax.set_yticklabels(["$-1$", "$-0.1$", "0", "0.1", "1"], fontsize=6.5)
        ax.minorticks_off(); ax.set_title(name, fontsize=7.5); ax.set_xlabel("Steering strength", fontsize=7.5)
    bx[0].set_ylabel("Departure slope\non valence", fontsize=7.5)
    bx[0].text(-0.5, 1.18, "(b)", transform=bx[0].transAxes, fontsize=8, fontweight="bold")
    h, l = bx[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.2, right=0.98, top=0.93, bottom=0.17)
    fig.savefig(OUT / "fig4_strength.pdf"); fig.savefig(OUT / "fig4_strength.png", dpi=300); plt.close(fig)


CALLCOL = {"worse": "#D9534F", "within": "#3775BA", "undecided": "#8C8C8C"}


def fig_h2():
    """R and D with their Holm-level bounds against the preregistered thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 1.35))
    for k, (key, title) in enumerate(MODELS):
        s = load("summary", key)[key]; h = s["H2"]; call = s["confirmatory"]["H2_call"]
        y = 2 - k
        for ax, st, b in ((axes[0], h["R"], h["bounds_at_holm_level"]["R"]),
                          (axes[1], h["D"], h["bounds_at_holm_level"]["D"])):
            ax.plot(b, [y, y], color=CALLCOL[call], lw=2.0, solid_capstyle="butt")
            ax.plot([st], [y], "o", color=CALLCOL[call], ms=4, mec="k", mew=0.4)
    axes[0].set_xscale("log"); axes[0].set_xlim(0.2, 16)
    axes[0].set_xticks([0.25, 1, 2.2, 10]); axes[0].set_xticklabels(["0.25", "1", "2.2", "10"])
    axes[0].minorticks_off()
    axes[0].axvline(2.2, color="k", lw=0.8, ls="--"); axes[0].axvline(1, color="0.7", lw=0.6)
    axes[1].axvline(0.10, color="k", lw=0.8, ls="--"); axes[1].axvline(0, color="0.7", lw=0.6)
    axes[1].set_xticks([0, 0.1, 0.2, 0.3]); axes[1].set_xticklabels(["0", "0.1", "0.2", "0.3"])
    axes[0].set_xlabel(r"Ratio $R$ ($\delta=2.2$)", fontsize=7.5)
    axes[1].set_xlabel(r"Difference $D$ ($\varepsilon=0.10$)", fontsize=7.5)
    for ax in axes:
        ax.set_ylim(-0.6, 2.6); ax.tick_params(labelsize=6.5)
    axes[0].set_yticks([2, 1, 0]); axes[0].set_yticklabels([t.split("-")[0] for _, t in MODELS], fontsize=7.5)
    axes[1].set_yticks([])
    axes[1].spines["left"].set_visible(False)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(OUT / "fig_h2.pdf"); fig.savefig(OUT / "fig_h2.png", dpi=300); plt.close(fig)


def fig_h3():
    """(a) Half-split residual correlations, emotion vs subreddit. (b) Transfer: error relative to the shared prediction."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.75), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for k, (key, title) in enumerate(MODELS):
        s = load("summary", key)[key]["H3a"]
        for j, v in enumerate("VCDG"):
            x = k * 5 + j
            ax.plot([x, x], [s["rS"][v], s["rE"][v]], color="0.75", lw=0.8, zorder=1)
            ax.scatter([x], [s["rS"][v]], s=14, c="#3775BA", marker="o", zorder=2,
                       label="Subreddit" if (k, j) == (0, 0) else None)
            ax.scatter([x], [s["rE"][v]], s=18, c="#D9534F", marker="D", edgecolors="k", lw=0.3, zorder=3,
                       label="Emotion" if (k, j) == (0, 0) else None)
            if v in s["supported_variables"]:
                ax.text(x, s["rE"][v] + 0.07, "*", ha="center", va="bottom", fontsize=9)
        ax.text(k * 5 + 1.5, -0.33, title.split("-")[0], ha="center", va="top", fontsize=7.5)
    ax.set_xticks([k * 5 + j for k in range(3) for j in range(4)])
    ax.set_xticklabels(["$V$", "$C$", "$D$", "$G$"] * 3, fontsize=7)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_ylim(-0.12, 1.05); ax.set_ylabel("Half-split correlation", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2, handletextpad=0.2)
    ax.set_title("(a) Replication across text halves", fontsize=8)
    ax = axes[1]
    w = 0.26
    for k, (key, title) in enumerate(MODELS):
        s = load("summary", key)[key]["H3b"]; base = s["nmse_common_E"]
        vals = [s["nmse_label_E"] / base, s["nmse_shuffled_label_E"] / base, 1 - s["relative_reduction_S"]]
        for m, (v, col, lab) in enumerate(zip(vals, ["#D9534F", "#F2B8B5", "#3775BA"],
                                              ["Emotion, own residual", "Emotion, shuffled", "Subreddit, own residual"])):
            ax.bar(k + (m - 1) * w, v, w, color=col, edgecolor="k", lw=0.4, label=lab if k == 0 else None)
            ci = json.loads((RES / f"explore_v7_h3b_ci_{key}.json").read_text())
            cik = {0: "ratio_own_E", 2: "ratio_own_S"}.get(m)
            if cik:
                lo, hi = ci[cik]["ci95"]
                ax.errorbar(k + (m - 1) * w, v, yerr=[[v - lo], [hi - v]], color="k", lw=0.8, capsize=1.5)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(3)); ax.set_xticklabels([t.split("-")[0] for _, t in MODELS], fontsize=7.5)
    ax.set_ylabel("Error relative to\nshared prediction", fontsize=7.5); ax.tick_params(labelsize=6.5)
    ax.set_ylim(0, 3.05); ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.legend(frameon=False, fontsize=6.3, loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.6)
    ax.set_title("(b) Transfer to other halves and frames", fontsize=8)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_h3.pdf"); fig.savefig(OUT / "fig_h3.png", dpi=300); plt.close(fig)




def fig_magnitude():
    """Size of the weight change, |theta| in bank-SD units (RMS over attributes), per family and for random directions."""
    fams = [("emotion", "Emotion", "#D9534F"), ("subreddit", "Subreddit", "#7FA7D9"), ("20ng", "Newsgroup", "#8CC78A"),
            ("random", "Random", "#BDBDBD")]
    fig, ax = plt.subplots(figsize=(3.1, 1.55))
    rng = np.random.default_rng(0)
    out = {}
    for k, (key, title) in enumerate(MODELS):
        d = load("figdata", key); sd = np.array(d["sd_bank"])
        for m, (fk, lab, col) in enumerate(fams):
            rows = d["random"] if fk == "random" else d["families"][fk]
            v = np.array([np.sqrt(np.mean((np.array(r["theta"]) / sd) ** 2)) for r in rows])
            x = k * 5 + m
            ax.boxplot([v], positions=[x], widths=0.7, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=col, edgecolor="k", lw=0.6), medianprops=dict(color="k", lw=0.9),
                       whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            ax.scatter(x + rng.uniform(-0.22, 0.22, len(v)), v, s=2.5, c="k", alpha=0.5, zorder=3, lw=0)
            out[(key, fk)] = float(np.median(v))
        ax.text(k * 5 + 1.5, -0.05, title.split("-")[0], ha="center", va="top", fontsize=7.5,
                transform=ax.get_xaxis_transform())
    ax.set_xticks([]); ax.set_xlim(-0.8, 14.8)
    ax.set_ylabel("Size of weight change\n(SD units)", fontsize=7.5); ax.tick_params(labelsize=6.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, edgecolor="k", lw=0.6, label=l) for _, l, c in fams], frameon=False,
              fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), handlelength=1.0, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_magnitude.pdf"); fig.savefig(OUT / "fig_magnitude.png", dpi=300); plt.close(fig)
    print({k: round(v, 2) for k, v in out.items()})




def fig_valence():
    """Exploratory: slope of the standardized residual on valence (positive=+1, negative=-1) with a stratified
    bootstrap over emotions (10,000 resamples)."""
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(3.1, 1.6))
    cols = {"gemma": "#D9534F", "mistral": "#3775BA", "llama": "#8C8C8C"}
    for k, (key, title) in enumerate(MODELS):
        d = load("figdata", key)
        lab = [r["label"] for r in d["families"]["emotion"]]
        R = np.array([r["std_resid"] for r in d["families"]["emotion"]])
        x = np.array([1.0 if e in POS else (-1.0 if e in NEG else np.nan) for e in lab]); m = ~np.isnan(x)
        R, x = R[m], x[m]
        sl = lambda Rm, xx: ((xx - xx.mean()) @ (Rm - Rm.mean(0))) / ((xx - xx.mean()) @ (xx - xx.mean()))
        pi, ni = np.flatnonzero(x > 0), np.flatnonzero(x < 0)
        B = np.array([sl(R[s], x[s]) for s in (np.concatenate([rng.choice(pi, len(pi)), rng.choice(ni, len(ni))])
                                               for _ in range(10000))])
        est, lo, hi = sl(R, x), np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)
        xs = np.arange(4) + (k - 1) * 0.22
        ax.errorbar(xs, est, yerr=[est - lo, hi - est], fmt="o", color=cols[key], ms=3.5, lw=1.1, capsize=1.8,
                    mec="k", mew=0.3, label=title.split("-")[0])
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Bonus\n($V$)", "Cost\n($C$)", "Item condition\n($D$)", "Finish time\n($G$)"], fontsize=6.5)
    ax.set_ylabel("Residual slope\non valence", fontsize=7.5); ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22),
              handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_valence.pdf"); fig.savefig(OUT / "fig_valence.png", dpi=300); plt.close(fig)


def fig_scatter_by_attr():
    """Appendix: measured vs calibrated prediction for each attribute (rows = models, columns = attributes)."""
    attrs = ["Bonus points ($V$)", "Cost points ($C$)", "Item condition ($D$)", "Finishing time ($G$)"]
    fig, axes = plt.subplots(3, 4, figsize=(6.3, 4.9))
    for r, (key, title) in enumerate(MODELS):
        d = load("figdata", key)
        for j in range(4):
            ax = axes[r, j]
            for fam, lab, col, mk, ms in FAM:
                x = np.array([row["pred"][j] for row in d["families"][fam]])
                y = np.array([row["theta"][j] for row in d["families"][fam]])
                ax.scatter(x, y, s=ms * 0.8, c=col, marker=mk, lw=0.3,
                           edgecolors="k" if fam == "emotion" else "none", label=lab)
            lim = np.array(ax.get_xlim() + ax.get_ylim()); lo, hi = lim.min(), lim.max()
            ax.plot([lo, hi], [lo, hi], color="0.35", lw=0.8, ls="--", zorder=1)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(attrs[j], fontsize=8)
            if r == 2:
                ax.set_xlabel("Predicted change", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{title.split('-')[0]}\nMeasured change", fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "figA_scatter_by_attr.pdf"); fig.savefig(OUT / "figA_scatter_by_attr.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_scatter(); fig_residuals(); fig_strength(); fig_h2(); fig_h3(); fig_magnitude(); fig_valence()
    fig_scatter_by_attr()
