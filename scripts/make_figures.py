"""Redraw the figures in docs/figures from docs/results.json and the synthetic generator.

Usage: python scripts/make_figures.py   (needs the 'figures' extra: pip install ".[figures]")
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
RES = json.loads((ROOT / "docs" / "results.json").read_text())

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
# blue = source sea / CV / core model; orange = target sea / public leaderboard / full ensemble
BLUE, ORANGE, GREY = "#257de0", "#e8662a", "#b3b3b3"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def _hbar(ax, labels, values, color, fmt="{:.3f}", xlim=None):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=color, height=0.55, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", color=INK, fontsize=9)
    if xlim:
        ax.set_xlim(*xlim)


# ---------------------------------------------------------------- 1. architecture
def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, color, dashed=False):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=1.6,
                edgecolor=color,
                facecolor=SURFACE,
                linestyle="--" if dashed else "-",
            )
        )
        ax.text(x + 0.12, y + h - 0.2, title, fontweight="bold", color=INK, va="top", fontsize=9.5)
        ax.text(x + 0.12, y + h - 0.52, body, color=INK2, va="top", fontsize=8.3, linespacing=1.35)

    def arrow(x0, y0, x1, y1, color=INK2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.3))

    box(
        0.1,
        2.0,
        2.0,
        1.9,
        "Inputs",
        "AIS messages\n(25 fields per message)\n\nContext tables: registry,\nhistory, port calls, licences,\nports, protected zones",
        INK2,
    )
    box(
        2.5,
        1.85,
        2.3,
        2.2,
        "Feature extraction",
        "\n".join(
            [
                "259 per-ship features",
                "kinematics, gaps, identity,",
                "encounters, licences, zones",
                "",
                "Gap thresholds and ranks are",
                "fitted on an unlabelled pool",
                "of the same sea",
            ]
        ),
        INK2,
    )
    ax.text(5.25, 4.85, "Core configuration (distributed, CPU)", color=BLUE, fontweight="bold", fontsize=10)
    box(5.2, 3.2, 1.75, 1.45, "ExtraTrees", "400 trees\n18 class\nprobabilities", BLUE)
    box(7.15, 3.2, 1.75, 1.45, "Stacker", "logistic regression\non log-probabilities\n+ 7 flags + type", BLUE)
    box(9.1, 3.2, 1.75, 1.45, "Decision layer", "18 Macro-F1\nclass weights\nargmax(p · w)", BLUE)
    ax.text(5.25, 2.2, "Full ensemble (documented, not distributed)", color=ORANGE, fontweight="bold", fontsize=10)
    box(
        5.2,
        0.15,
        3.75,
        1.85,
        "Nine model families",
        "\n".join(
            [
                "ExtraTrees · LightGBM + ExtraTrees",
                "trees + tabular/CNN net · trees + contrastive net",
                "trees + network flag · family specialists",
                "attention (thinned cadence) · attention (GCE loss)",
                "attention-tabular hybrid; each family has its own",
                "stacker and decision weights",
            ]
        ),
        ORANGE,
        dashed=True,
    )
    box(9.1, 0.15, 1.75, 1.85, "Aggregation", "mean of decided,\nrow-normalised\nscores, equal\nweights (1/9)", ORANGE, dashed=True)
    arrow(2.1, 2.95, 2.5, 2.95)
    arrow(4.8, 3.3, 5.2, 3.9, BLUE)
    arrow(6.95, 3.92, 7.15, 3.92, BLUE)
    arrow(8.9, 3.92, 9.1, 3.92, BLUE)
    arrow(4.8, 2.6, 5.2, 1.4, ORANGE)
    ax.text(4.1, 1.35, "features and raw\nmessage sequences", color=INK2, fontsize=7.8, ha="center", va="top")
    arrow(8.95, 1.07, 9.1, 1.07, ORANGE)
    ax.text(9.98, 2.6, "label: one of 18\nbehaviours per ship", ha="center", va="center", color=INK, fontsize=9)
    arrow(9.98, 3.2, 9.98, 2.88, BLUE)
    arrow(9.98, 2.0, 9.98, 2.32, ORANGE)
    _save(fig, "architecture.png")


# ---------------------------------------------------------------- 2. synthetic tracks
def synthetic_tracks():
    import numpy as np

    from dark_fleet.synthetic import BEHAVIOURS, make_tracks

    titles = {
        "transit": "Transit",
        "trawling": "Trawling (back-and-forth tows)",
        "at_anchor": "At anchor",
        "drifting": "Drifting with the current",
        "going_dark": "Going dark (26 h gap)",
        "position_jump": "Position jump",
        "rendezvous": "Rendezvous (two ships)",
        "identity_swap": "Identity swap (two ships)",
    }
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    for ax, b in zip(axes.ravel(), BEHAVIOURS):
        tracks = make_tracks(b, "SYN", seed=11)
        for t, col in zip(tracks, (BLUE, ORANGE)):
            p = t.pings.sort("ts")
            lon, lat, ts = p["lon"].to_numpy(), p["lat"].to_numpy(), p["ts"].to_numpy()
            step_km = np.hypot(np.diff(lat) * 111.2, np.diff(lon) * 111.2 * np.cos(np.radians(lat[1:])))
            implied_kn = step_km / np.maximum(np.diff(ts), 1) * 3600 / 1.852
            gaps = np.where((np.diff(ts) > 6 * 3600) | (implied_kn > 30))[0]
            seg = np.split(np.arange(len(ts)), gaps + 1)
            for s in seg:
                ax.plot(lon[s], lat[s], color=col, linewidth=1.4)
            ax.scatter(lon[0], lat[0], s=22, color=col, zorder=3, edgecolor=SURFACE, linewidth=1)
            for g in gaps:
                ax.plot(lon[g : g + 2], lat[g : g + 2], color=col, linewidth=1.2, linestyle=":")
        ax.set_title(titles[b], fontsize=9.5)
        ax.tick_params(labelsize=7.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.locator_params(nbins=4)
    fig.suptitle(
        "Synthetic AIS tracks generated by dark_fleet.synthetic (illustrative; not competition data)",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.01,
        0.005,
        "Longitude / latitude in degrees. Dot = first message; dotted line = reporting gap or implied speed above 30 knots; "
        "orange = second ship of a pair.",
        color=INK2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    _save(fig, "synthetic_tracks.png")


# ---------------------------------------------------------------- 3. feature groups
def feature_groups():
    g = RES["feature_groups"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    _hbar(ax, list(g), list(g.values()), BLUE, fmt="{:d}", xlim=(0, max(g.values()) * 1.15))
    ax.set_xlabel("number of features")
    ax.set_title(f"{RES['n_features']} per-ship features in eight groups")
    _save(fig, "feature_groups.png")


# ---------------------------------------------------------------- 4. progression
def progression():
    rows = RES["progression"]
    labels = [r["stage"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    y = list(range(len(rows)))[::-1]
    a1.plot([r["public"] for r in rows], y, color=ORANGE, linewidth=2, marker="o", markersize=7)
    for yi, r in zip(y, rows):
        a1.text(r["public"] + 0.0006, yi + 0.18, f"{r['public']:.4f}", color=INK, fontsize=8.5)
    a1.set_yticks(y, labels)
    a1.set_xlim(0.395, 0.428)
    a1.set_title("Public leaderboard Macro-F1 (target sea)")
    a1.grid(axis="y", visible=False)
    pts = [(yi, r["cv_sg5"]) for yi, r in zip(y, rows) if r["cv_sg5"] is not None]
    a2.plot([p[1] for p in pts], [p[0] for p in pts], color=BLUE, linewidth=2, marker="o", markersize=7)
    for yi, v in pts:
        a2.text(v + 0.0003, yi + 0.18, f"{v:.4f}", color=INK, fontsize=8.5)
    a2.set_xlim(0.364, 0.380)
    a2.set_title("Nested grouped CV Macro-F1 (source sea)")
    a2.grid(axis="y", visible=False)
    fig.text(
        0.01,
        -0.03,
        "Public scores are on about 30% of the 15,000 test ships; CV is out-of-fold on noisy labels, so the two "
        "scales differ. Missing CV points: only paired differences were recorded for those stages.",
        color=INK2,
        fontsize=8.5,
    )
    _save(fig, "performance_progression.png")


# ---------------------------------------------------------------- 5. decision layer
def decision_layer():
    c = RES["core"]
    ab = c["ablation_sg5"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})
    labels = ["ExtraTrees, argmax", "+ stacker, argmax", "+ stacker, Macro-F1 weights (single fit)", "+ stacker, bagged Macro-F1 weights"]
    vals = [ab["extratrees_base_argmax"], ab["stacker_argmax"], ab["stacker_coord"], ab["stacker_bag"]]
    _hbar(a1, labels, vals, [GREY, GREY, BLUE, BLUE], xlim=(0, 0.45))
    a1.set_xlabel("nested grouped CV Macro-F1")
    a1.set_title("Decision layer ablation (core model)")
    sc = [
        ("none", "no shift"),
        ("lognorm0.5", "random prior shift, σ=0.5"),
        ("lognorm1.0", "random prior shift, σ=1.0"),
        ("rare_x1/3", "rare classes ÷3"),
        ("rare_x3", "rare classes ×3"),
    ]
    import numpy as np

    y = np.arange(len(sc))[::-1]
    sh = c["prior_shift_sg5"]
    a2.barh(
        y + 0.18, [sh["argmax"][k]["mean"] for k, _ in sc], height=0.34, color=GREY, label="stacker argmax", edgecolor=SURFACE, linewidth=2
    )
    a2.barh(
        y - 0.18,
        [sh["bag"][k]["mean"] for k, _ in sc],
        height=0.34,
        color=BLUE,
        label="bagged Macro-F1 weights",
        edgecolor=SURFACE,
        linewidth=2,
    )
    for yi, (k, _) in zip(y, sc):
        a2.text(sh["bag"][k]["mean"], yi - 0.18, f" {sh['bag'][k]['mean']:.3f}", va="center", fontsize=8.5, color=INK)
        a2.text(sh["argmax"][k]["mean"], yi + 0.18, f" {sh['argmax'][k]['mean']:.3f}", va="center", fontsize=8.5, color=INK)
    a2.set_yticks(y, [s for _, s in sc])
    a2.set_xlim(0, 0.45)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("mean Macro-F1 under re-weighted class priors")
    a2.set_title("Robustness to class-prior shift")
    a2.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=8.5)
    _save(fig, "decision_layer.png")


# ---------------------------------------------------------------- 6. cadence shift
def cadence_shift():
    cad = RES["reporting_cadence"]
    t = RES["trajectory_case_study"]
    names = ["Source sea\n(labelled)", "Target sea\n(unlabelled)", "Target sea\n(test)"]
    keys = ["source_labelled", "target_unlabelled", "target_test"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw={"wspace": 0.45})
    for ax, field, title, fmt in (
        (axs[0], "median_messages_per_ship", "Median messages per ship", "{:.0f}"),
        (axs[1], "median_interval_s", "Median interval between messages (s)", "{:.0f}"),
    ):
        v = [cad[k][field] for k in keys]
        ax.bar(names, v, color=[BLUE, ORANGE, ORANGE], width=0.6, edgecolor=SURFACE, linewidth=2)
        for i, x in enumerate(v):
            ax.text(i, x, fmt.format(x), ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    d = t["drift_residual_all_features"]
    labels = ["CV\ngrouped", "CV\nby month", "CV\nlatitude", "Public\n(target)"]
    vals = d["cv_delta"] + [d["public"] - t["baseline"]["public"]]
    ax = axs[2]
    ax.bar(labels, vals, color=[BLUE, BLUE, BLUE, ORANGE], width=0.6, edgecolor=SURFACE, linewidth=2)
    ax.axhline(0, color=INK2, linewidth=1)
    for i, x in enumerate(vals):
        ax.text(i, x, f"{x:+.4f}", ha="center", va="bottom" if x > 0 else "top", fontsize=9, color=INK)
    ax.set_ylim(-0.0115, 0.0085)
    ax.set_title("Raw-trajectory correction: Macro-F1 change", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", labelsize=8.5)
    fig.text(
        0.01,
        -0.06,
        "Left, centre: the target sea is reported less often. Right: a correction that improved every source-sea "
        "validation protocol lowered the public target-sea score; predicted drifting ships rose from "
        f"{d['baseline_test_predicted_drifting']} to {d['test_predicted_drifting']}.",
        color=INK2,
        fontsize=8.5,
    )
    _save(fig, "cadence_shift.png")


if __name__ == "__main__":
    architecture()
    synthetic_tracks()
    feature_groups()
    progression()
    decision_layer()
    cadence_shift()
