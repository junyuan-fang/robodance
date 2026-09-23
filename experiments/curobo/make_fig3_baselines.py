"""Generate the 3 paper figures for dancefleet from real project data.
Run with: /home/xinmiao/.conda/envs/curobo/bin/python make_figures.py
All numbers below are transcribed directly from:
  - results/pareto_v0/pareto_metrics_merged_20260721.json      (Fig 1)
  - notes/fleet_expand_3robot_report.md + fleet_expand_2more_report.md (Fig 2)
  - results/baseline_v0/B6_SUMMARY.md, B3_SUMMARY.md, LAFAN1_SUMMARY.md,
    results/baseline_v0/b3_build_meta.json                     (Fig 3)
"""
import json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

OUT_DIRS = [
    "/home/xinmiao/code/dancefleet/overleaf/figures",
    "/home/xinmiao/code/dancefleet/paper/figures",
]

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "font.family": "serif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-reasonable, distinguishable-by-shape-too palette
C_GREY = "#9a9a9a"
C_RED = "#d1495b"
C_GOLD = "#e6a817"
C_BLUE = "#1f6f9c"
C_GREEN = "#2e9e5b"
C_DARK = "#2b2b2b"


def save(fig, name):
    for d in OUT_DIRS:
        fig.savefig(f"{d}/{name}.pdf", bbox_inches="tight")
        fig.savefig(f"{d}/{name}.png", bbox_inches="tight", dpi=300)
    print(f"saved {name}.pdf/.png to {OUT_DIRS}")


# ---------------------------------------------------------------------------
# Figure 1: Pareto frontier / over-regularization trap
# ---------------------------------------------------------------------------

def fig1():
    d = json.load(open(
        "/home/xinmiao/code/dancefleet/results/pareto_v0/pareto_metrics_merged_20260721.json"))
    rows = d["rows"]
    assert len(rows) == 24

    def pts(seq):
        rs = [r for r in rows if r["seq"] == seq]
        rs.sort(key=lambda r: r["k"])
        return rs

    seq_marker = {"walk1": "o", "dance1": "s", "fight1": "^"}

    fig, ax = plt.subplots(figsize=(3.6, 3.3))

    # All 24 grid points as small grey dots (context), all 3 sequences overlaid.
    # Single combined legend entry (marker shapes still distinguish sequences
    # visually; a per-sequence legend line would only add clutter here).
    for i, seq in enumerate(["walk1", "dance1", "fight1"]):
        rs = pts(seq)
        x = [r["skate_cm_s"] for r in rs]
        y = [r["track_mean_cm"] * 10.0 for r in rs]  # cm -> mm
        lbl = "Pareto sweep grid, all 3 seq.\n(24 pts, $k\\in\\{0..10\\}$)" if i == 0 else None
        ax.scatter(x, y, s=18, marker=seq_marker[seq], facecolor=C_GREY,
                   edgecolor="none", alpha=0.6, zorder=2, label=lbl)

    # Special points, on fight1 (the sequence the design spec flags as
    # cleanest: over-regularization hurt skate worst there, and it is also
    # the sequence where k=1.0 turns out fully DOMINATED, not just off-curve
    # -- see report for why fight1 was chosen over overlaying all 3).
    f = {r["k"]: r for r in pts("fight1")}
    k0 = f[0.0]
    k005 = f[0.05]
    k1 = f[1.0]

    def xy(r):
        return r["skate_cm_s"], r["track_mean_cm"] * 10.0

    x0, y0 = xy(k0)
    x005, y005 = xy(k005)
    x1, y1 = xy(k1)

    # dashed arrow tracing the real (2-point) non-dominated frontier: k=0 -> k=0.05
    ax.annotate("", xy=(x005, y005), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", linestyle=(0, (4, 3)),
                                 color=C_DARK, lw=1.1, shrinkA=6, shrinkB=6),
                zorder=3)

    ax.scatter([x0], [y0], marker="^", s=95, facecolor=C_RED, edgecolor="black",
               linewidth=0.6, zorder=5, label="fight1, $k$=0 (near-zero reg.)")
    ax.scatter([x005], [y005], marker="*", s=230, facecolor=C_GOLD, edgecolor="black",
               linewidth=0.6, zorder=6, label="fight1, $k$=0.05 (pareto_v0 knee)")
    ax.scatter([x1], [y1], marker="X", s=110, facecolor=C_BLUE, edgecolor="black",
               linewidth=0.6, zorder=5, label="fight1, $k$=1.0 (round-2 default)")

    # Free region for annotations: upper-middle (x~19-27, y~20-26) is empty.
    ax.annotate("over-regularization trap:\ndominated on BOTH axes\nby $k$=0.05 (worse skate\nAND worse tracking)",
                xy=(x1, y1), xytext=(19.5, 22.8),
                fontsize=6.6, ha="left", va="top", color=C_BLUE,
                arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.8, alpha=0.9,
                                 shrinkA=2, shrinkB=4))
    ax.annotate("knee: min skate,\nsmall tracking cost", xy=(x005, y005),
                xytext=(x005 - 6.3, y005 - 6.6), fontsize=6.8, ha="left", va="top",
                color="#8a6d0a",
                arrowprops=dict(arrowstyle="-|>", color="#8a6d0a", lw=0.7, alpha=0.9,
                                 shrinkA=2, shrinkB=4))
    ax.annotate("$k$=0: best tracking,\nstill worse skate than knee", xy=(x0, y0),
                xytext=(x0 - 0.5, y0 + 5.3), fontsize=6.8, ha="left", va="bottom",
                color=C_RED,
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.7, alpha=0.9,
                                 shrinkA=2, shrinkB=4))

    ax.set_xlabel("foot skate (cm/s), lower is better")
    ax.set_ylabel("tracking error vs. B1 (mm), lower is better")
    ax.set_title("Fidelity vs. consistency Pareto sweep\n(Unitree G1, 8 $k$ values $\\times$ 3 LAFAN1 seq.)")
    ax.set_xlim(4, 44)
    ax.set_ylim(-1, 28)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="lower right", framealpha=0.92, handletextpad=0.5, borderpad=0.45,
              labelspacing=0.5, fontsize=6.3)
    fig.tight_layout()
    save(fig, "fig1_pareto_frontier")
    plt.close(fig)

    return dict(k0=(x0, y0), k005=(x005, y005), k1=(x1, y1))


# ---------------------------------------------------------------------------
# Figure 2: morphological scaling law
# ---------------------------------------------------------------------------

def fig2():
    # (robot, DOF, mean null-space ratio, is_new) -- FULL FLEET n=12.
    # Prior 6 verified against notes/fleet_expand_3robot_report.md Sec.4 +
    # fleet_expand_2more_report.md Sec.4; NEW 6 from
    # results/fleet_v0/null_space_final6_agg.json (notes/fleet_expand_final6_report.md).
    data = [
        ("noetix\\_n2", 18, 0.8005, True),
        ("unitree\\_h1", 19, 0.8214, False),
        ("booster\\_t1", 23, 0.8158, True),
        ("pm01", 24, 0.8757, True),
        ("pnd\\_adam", 25, 0.8906, False),
        ("unitree\\_h1\\_2", 27, 0.9087, False),
        ("kuavo", 29, 0.8988, True),
        ("tienkung", 29, 0.9282, False),
        ("unitree\\_g1", 29, 0.9315, False),
        ("unitree\\_h2", 31, 0.9175, False),
        ("agibot\\_x2", 31, 0.9180, True),
        ("limx\\_oli", 31, 0.8866, True),
    ]
    dof = np.array([x[1] for x in data], dtype=float)
    ratio = np.array([x[2] for x in data], dtype=float)
    is_new = np.array([x[3] for x in data], dtype=bool)

    res = stats.linregress(dof, ratio)
    slope, intercept, r, p = res.slope, res.intercept, res.rvalue, res.pvalue
    r2 = r ** 2

    xx = np.linspace(dof.min() - 1.5, dof.max() + 1.5, 200)
    yy = slope * xx + intercept

    # 95% CI band via standard error of the prediction (t-distribution, n-2 dof)
    n = len(dof)
    dof_mean = dof.mean()
    s_err = np.sqrt(np.sum((ratio - (slope * dof + intercept)) ** 2) / (n - 2))
    tval = stats.t.ppf(0.975, n - 2)
    se_pred = s_err * np.sqrt(1.0 / n + (xx - dof_mean) ** 2 / np.sum((dof - dof_mean) ** 2))
    ci = tval * se_pred

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.fill_between(xx, yy - ci, yy + ci, color=C_GREY, alpha=0.28, linewidth=0,
                     label="95% CI (fit)")
    ax.plot(xx, yy, color=C_RED, lw=1.4, zorder=3, label="linear fit")
    ax.scatter(dof[~is_new], ratio[~is_new], s=48, facecolor=C_BLUE, edgecolor="black",
               linewidth=0.6, zorder=4, label="prior fleet (n=6)")
    ax.scatter(dof[is_new], ratio[is_new], s=52, marker="D", facecolor=C_GOLD,
               edgecolor="black", linewidth=0.6, zorder=5, label="new fleet (n=6)")

    # 12 points crowd; label only the scientifically salient ones: the new
    # low-DOF extreme (noetix_n2, below the prior 19-DOF minimum) and the two
    # topology outliers pulling the fit down (booster_t1's 4-DOF arms,
    # limx_oli's parallel-linkage legs).
    label_cfg = {
        "noetix\\_n2":  ((5, -2), "left"),
        "booster\\_t1": ((4, -9), "left"),
        "limx\\_oli":   ((5, -3), "left"),
    }
    for name, x, y, _new in data:
        if name not in label_cfg:
            continue
        offset, ha = label_cfg[name]
        ax.annotate(name.replace("\\_", "_"), (x, y), textcoords="offset points",
                    xytext=offset, fontsize=6.3, color="#333333", ha=ha)

    eq_text = (f"$y = {slope:.4f}x + {intercept:.3f}$\n"
               f"$R^2 = {r2:.3f}$,  $p = {p:.1e}$\n"
               f"Pearson $r = {r:.3f}$, $n=12$")
    ax.text(0.03, 0.97, eq_text, transform=ax.transAxes, fontsize=7.2,
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor="#888888", linewidth=0.6, alpha=0.92))

    ax.set_xlabel("actuated DOF")
    ax.set_ylabel("mean null-space ratio $\\Vert P_{\\mathrm{null}}\\Delta q\\Vert / \\Vert\\Delta q\\Vert$")
    ax.set_title("Null-space ratio scales with robot DOF\n(12 robots, mean over walk1/dance1/fight1 @ $k$=0.05)")
    ax.set_xlim(16, 34)
    ax.set_ylim(0.78, 0.97)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig2_morphology_scaling")
    plt.close(fig)

    return dict(slope=slope, intercept=intercept, r=r, r2=r2, p=p, n=n)


# ---------------------------------------------------------------------------
# Figure 3: normalized baseline comparison bar chart
# ---------------------------------------------------------------------------

def fig3():
    # Raw numbers, all G1, mean over walk1/dance1/fight1 (the 3 sequences
    # every baseline in this project was run on), from
    # results/baseline_v0/B6_SUMMARY.md's per-sequence table (B1, B3, B6-IK,
    # B6-MPC, Ours) and results/baseline_v0/LAFAN1_SUMMARY.md Sec.3 (B5).
    seqs = ["walk1", "dance1", "fight1"]

    skate = {
        "B1":     [11.21, 11.55, 18.15],
        "B3":     [9.91, 9.59, 15.51],
        "B5":     [22.65, 14.13, 23.56],
        "B6-IK":  [51.33, 24.98, 44.85],
        "B6-MPC": [40.43, 26.98, 26.20],
        "Ours":   [7.31, 10.15, 17.01],
    }
    jerk = {
        "B1":     [432.6, 1856.0, 1018.3],
        "B3":     [299.3, 786.0, 469.2],
        "B5":     [305, 1016, 631],
        "B6-IK":  [561.5, 981.2, 817.2],
        "B6-MPC": [352.3, 683.1, 374.5],
        "Ours":   [86.3, 191.3, 132.0],
    }
    selfcoll = {
        "B1":     [0.55, 7.56, 2.78],
        "B3":     [0.55, 7.51, 2.64],
        "B5":     [5.8, 16.6, 10.5],
        "B6-IK":  [30.82, 42.93, 57.51],
        "B6-MPC": [86.21, 12.98, 1.28],
        "Ours":   [0.04, 2.46, 1.25],
    }
    # wall-clock seconds/sequence; B1/B5 never separately benchmarked in this
    # project (per B6_SUMMARY.md caveats) -> omitted, not guessed.
    wallclock = {
        "B3":     [1.91, 0.42, 0.76],       # results/baseline_v0/b3_build_meta.json, unitree_g1 rows
        "B6-IK":  [165.96, 83.82, 160.10],  # B6_SUMMARY.md
        "B6-MPC": [319.86, 159.37, 290.25], # B6_SUMMARY.md
        "Ours":   [3.15, 2.13, 2.32],       # B6_SUMMARY.md ("Ours (Pareto k=0.05)" rows)
    }

    def avg(d):
        return {k: float(np.mean(v)) for k, v in d.items()}

    skate_a, jerk_a, sc_a, wc_a = avg(skate), avg(jerk), avg(selfcoll), avg(wallclock)

    methods_full = ["B1", "B3", "B5", "B6-IK", "B6-MPC", "Ours"]
    methods_speed = ["B3", "B6-IK", "B6-MPC", "Ours"]

    # Convention: for every metric the RAW value is lower-is-better
    # (skate cm/s, jerk rad/s^3, self-collision % frames, wall-clock s).
    # normalized_bar[method] = ours_raw / method_raw.
    # Ours = 1.0 by construction; a bar > 1 means that baseline actually beats
    # Ours on that raw metric; a bar < 1 means Ours beats that baseline.
    # "Speed" axis label uses "up-arrow" framing (throughput) but is computed
    # from the same wall-clock ratio -- taller is always better, uniformly.
    def norm(raw_dict, methods):
        ours = raw_dict["Ours"]
        return {m: ours / raw_dict[m] for m in methods}

    n_skate = norm(skate_a, methods_full)
    n_jerk = norm(jerk_a, methods_full)
    n_sc = norm(sc_a, methods_full)
    n_speed = norm(wc_a, methods_speed)

    # booster_t1 self-collision reference (B1 raw IK), root-caused to a real
    # MJCF modeling bug (thigh/calf capsules 2 kinematic hops apart, sized to
    # overlap even at rest -- LAFAN1_SUMMARY.md Sec.7), NOT a generic mesh
    # defect. Mean over its 10 LAFAN1 sequences = 86.53% (LAFAN1_SUMMARY.md
    # Sec.4 cross-robot table); per-sequence range 75.4-94.2% (Sec.1 table).
    booster_selfcoll_mean = 86.53
    booster_norm = sc_a["Ours"] / booster_selfcoll_mean

    method_colors = {
        "B1": "#7f7f7f", "B3": "#c9a227", "B5": "#8e6ab8",
        "B6-IK": "#c76a3f", "B6-MPC": "#a34a3f", "Ours": C_GREEN,
    }

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.7), sharey=False)
    panels = [
        ("Speed ↑\n(1/wall-clock, ours=1)", n_speed, methods_speed, axes[0], None),
        ("Skate ↓\n(ours/baseline)", n_skate, methods_full, axes[1], None),
        ("Jerk ↓\n(ours/baseline)", n_jerk, methods_full, axes[2], None),
        ("Self-collision ↓\n(ours/baseline)", n_sc, methods_full, axes[3], booster_norm),
    ]

    for title, nd, methods, ax, extra_ref in panels:
        vals = [nd[m] for m in methods]
        colors = [method_colors[m] for m in methods]
        bars = ax.bar(range(len(methods)), vals, color=colors, edgecolor="black",
                       linewidth=0.5, width=0.68, zorder=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=38, ha="right", fontsize=6.6)
        ax.axhline(1.0, color=C_GREEN, lw=1.0, linestyle=(0, (5, 3)), zorder=2, alpha=0.85)
        ax.set_title(title, fontsize=7.6)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5, zorder=0)
        ymax = max(vals + [1.0]) * 1.28
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=5.6, rotation=0)
        if extra_ref is not None:
            ax.axhline(extra_ref, color="#b02020", lw=1.1, linestyle=(0, (2, 2)), zorder=2)
            # The dashed ref line sits near the bottom (ours 0.01x of 86.5%),
            # right where the tiny B6-IK/B6-MPC bar-value labels (0.03/0.04)
            # live. Move the TEXT up into the panel's empty mid-left region
            # (all six bars except Ours are <=0.35) so it no longer overlaps
            # those labels; colour ties it to the red dashed line.
            ax.text(0.03, 0.62,
                    "booster_t1 ref\n86.5% self-coll.\n(dashed line;\nours 0.01$\\times$)",
                    transform=ax.transAxes, fontsize=5.3, color="#b02020",
                    va="top", ha="left", linespacing=1.25)
            ymax = max(ymax, 1.0 * 1.28)
        ax.set_ylim(0, ymax)
        if ax is axes[0]:
            ax.set_ylabel("normalized score (ours = 1.0, taller = better)", fontsize=7)

    # Missing-data note for B1/B5 on the Speed panel
    axes[0].text(0.02, 0.98, "B1/B5 wall-clock\nnot measured", transform=axes[0].transAxes,
                 fontsize=5.4, va="top", ha="left", color="#666666", style="italic")

    fig.suptitle("Normalized baseline comparison, Unitree G1 mean over walk1/dance1/fight1\n"
                  "(green dashed line = our method's reference level, 1.0; taller bar = better on that axis)",
                  fontsize=7.6, y=1.06)
    fig.tight_layout()
    save(fig, "fig3_baseline_comparison")
    plt.close(fig)

    return dict(skate_a=skate_a, jerk_a=jerk_a, sc_a=sc_a, wc_a=wc_a,
                n_skate=n_skate, n_jerk=n_jerk, n_sc=n_sc, n_speed=n_speed,
                booster_norm=booster_norm, booster_mean=booster_selfcoll_mean)


if __name__ == "__main__":
    # This repo-canonical script regenerates ONLY Fig 3 (normalized baseline
    # bars). Fig 1 is owned by curobo/make_fig1_pareto.py and the current Fig 2
    # by curobo/make_fig2_floor.py (the null-space FLOOR reframe); fig1()/fig2()
    # below are retained for provenance but not run, so we do not overwrite
    # those figures or emit the superseded fig2_morphology_scaling.
    for d in OUT_DIRS:
        import os
        os.makedirs(d, exist_ok=True)

    r3 = fig3()
    print("Fig3 raw means:")
    for k in ["skate_a", "jerk_a", "sc_a", "wc_a"]:
        print(" ", k, r3[k])
    print("Fig3 normalized:")
    for k in ["n_skate", "n_jerk", "n_sc", "n_speed"]:
        print(" ", k, {m: round(v, 4) for m, v in r3[k].items()})
    print("booster_t1 selfcoll norm:", r3["booster_norm"], "mean%", r3["booster_mean"])
