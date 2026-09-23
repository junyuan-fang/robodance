#!/usr/bin/env python
"""Regenerate the reframed null-space Fig 2 (observed vs dimensional floor +
excess) as BOTH png and vector pdf, from results/nullspace_floor/floor_summary.json
and floor_extended_stats.json. Writes fig2_nullspace_floor.{png,pdf} to both
overleaf/figures/ and paper/figures/. Data-only, no recomputation.

Run: /home/xinmiao/.conda/envs/curobo/bin/python curobo/make_fig2_floor.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NS = os.path.join(ROOT, "results", "nullspace_floor")
summary = json.load(open(os.path.join(NS, "floor_summary.json")))
ext = json.load(open(os.path.join(NS, "floor_extended_stats.json")))
kp = ext["keypoint_class"]

robots = summary["robots"]
dof = np.array([r["actuated_dof"] for r in robots], float)
obs = np.array([r["r_obs"] for r in robots], float)
floor = np.array([r["floor_analytic"] for r in robots], float)
excess = np.array([r["excess"] for r in robots], float)
names = [r["robot"] for r in robots]
is_elbow = np.array([kp[r["robot"]] == "elbow" for r in robots])

regs = summary["regressions"]
obs_slope = regs["observed_vs_DOF"]["slope"]
obs_int = regs["observed_vs_DOF"]["intercept"]
flr_slope = regs["floor_vs_DOF"]["slope"]
exc_slope = regs["excess_vs_DOF"]["slope"]
exc_int = regs["excess_vs_DOF"]["intercept"]
exc_r = regs["excess_vs_DOF"]["r"]
exc_p = regs["excess_vs_DOF"]["p"]
tt = ext["excess_one_sample_ttest"]

xs = np.linspace(16.5, 32, 200)
# random-Δq floor closed form sqrt((n-9)/(n+6)); n = actuated DOF
floor_curve = np.sqrt((xs - 9) / (xs + 6))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.4))

# ---- Left panel: observed vs dimensional floor ----
axL.plot(xs, floor_curve, "k--", lw=1.6,
         label=r"random-$\Delta q$ floor  $\sqrt{(n-9)/(n+6)}$")
axL.plot(dof, floor, "x", color="0.35", ms=8, mew=1.8,
         label="per-robot analytic floor")
axL.scatter(dof[~is_elbow], obs[~is_elbow], s=90, c="#1f77b4",
            edgecolors="k", zorder=5, label="observed ratio (wrist/hand-tracked)")
axL.scatter(dof[is_elbow], obs[is_elbow], s=120, marker="^", c="#d62728",
            edgecolors="k", zorder=6, label="observed ratio (ELBOW-tracked)")
axL.plot(xs, obs_slope * xs + obs_int, "-", color="#1f77b4", lw=1.6, alpha=0.8)
# Points coincide at DOF 29 (g1/tienkung/kuavo) and 31 (agibot/h2/limx), so
# labelling all 12 collides illegibly. Label only the narratively salient
# robots (low-DOF endpoint noetix_n2, the two topology low-outliers booster_t1
# & limx_oli, and the flagship g1) with leader lines; shape+colour of the
# legend already encode wrist- vs elbow-tracked for the rest.
by_name = {n: (d, o, e) for n, d, o, e in zip(names, dof, obs, excess)}
def leader(ax, name, tx, ty, use_excess, ha="left"):
    d, o, e = by_name[name]
    y = e if use_excess else o
    ax.annotate(name.replace("_", r"\_") if False else name, (d, y),
                xytext=(tx, ty), fontsize=6.6, color="#222222", ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#8a8a8a", lw=0.7,
                                shrinkA=1, shrinkB=3))
for nm, tx, ty, ha in [("noetix_n2", 16.7, 0.865, "left"),
                        ("booster_t1", 22.8, 0.735, "left"),
                        ("unitree_g1", 26.3, 0.965, "left"),
                        ("limx_oli", 31.4, 0.845, "left")]:
    leader(axL, nm, tx, ty, use_excess=False, ha=ha)
axL.text(0.03, 0.965, "12 robots plotted;\n4 labelled for reference",
         transform=axL.transAxes, fontsize=6.2, color="#555555", va="top",
         ha="left", style="italic")
axL.set_xlabel("actuated DOF ($n$)")
axL.set_ylabel(r"null-space ratio $\Vert P_{null}\Delta q\Vert/\Vert\Delta q\Vert$")
axL.set_title("Observed vs dimensional floor\n"
              f"obs slope {obs_slope:+.4f}  |  floor slope {flr_slope:+.4f} (STEEPER)",
              fontsize=10)
axL.legend(fontsize=7.5, loc="lower right")
axL.set_ylim(0.55, 1.0)
axL.grid(alpha=0.25)

# ---- Right panel: excess ----
axR.plot(xs, exc_slope * xs + exc_int, "-", color="#2ca02c", lw=1.8,
         label=f"excess fit: slope={exc_slope:.4f}\nr={exc_r:.2f}, p={exc_p:.2f} (n.s.)")
axR.scatter(dof[~is_elbow], excess[~is_elbow], s=90, c="#2ca02c",
            edgecolors="k", zorder=5, label="excess (wrist/hand)")
axR.scatter(dof[is_elbow], excess[is_elbow], s=120, marker="^", c="#d62728",
            edgecolors="k", zorder=6, label="excess (ELBOW-tracked)")
for nm, tx, ty, ha in [("noetix_n2", 16.7, 0.208, "left"),
                        ("booster_t1", 22.6, 0.083, "left"),
                        ("unitree_g1", 27.2, 0.206, "left"),
                        ("limx_oli", 31.4, 0.088, "left")]:
    leader(axR, nm, tx, ty, use_excess=True, ha=ha)
axR.set_xlabel("actuated DOF ($n$)")
axR.set_ylabel("excess over floor (observed $-$ floor)")
axR.set_title("Excess = the non-trivial signal\n"
              "flat/slightly-DECREASING with DOF; all $>0$ "
              f"(t={tt['t']:.1f}, p={tt['p']:.0e})", fontsize=10)
axR.legend(fontsize=7.5, loc="lower left")
axR.set_ylim(0.0, 0.23)
axR.grid(alpha=0.25)

fig.tight_layout()
for d in [os.path.join(ROOT, "overleaf", "figures"),
          os.path.join(ROOT, "paper", "figures")]:
    fig.savefig(os.path.join(d, "fig2_nullspace_floor.png"), dpi=200)
    fig.savefig(os.path.join(d, "fig2_nullspace_floor.pdf"))
    print("wrote", d)
print("mean excess", tt["mean"], "t", tt["t"], "p", tt["p"])
