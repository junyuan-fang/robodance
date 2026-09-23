#!/usr/bin/env python
"""Regenerate Fig 1 (Pareto over-regularization trap) as png+pdf from
results/pareto_v0/pareto_metrics_merged_20260721.json, fixing the legibility
issue flagged by review (annotations collided with the legend box). Legend
moved to the empty lower-right; the three fight1 callouts repositioned to
clear both the legend and each other. Data-only, no recomputation.

Run: /home/xinmiao/.conda/envs/curobo/bin/python curobo/make_fig1_pareto.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
rows = json.load(open(os.path.join(
    ROOT, "results", "pareto_v0", "pareto_metrics_merged_20260721.json")))["rows"]

# skate (cm/s, x)  vs  tracking error to B1 (mm, y)
def xy(r):
    return r["skate_cm_s"], r["track_mean_cm"] * 10.0

markers = {"walk1": "o", "dance1": "s", "fight1": "^"}
fig, ax = plt.subplots(figsize=(5.4, 4.3))

# grey context: all 24 runs, marker shape per sequence
for r in rows:
    x, y = xy(r)
    ax.scatter(x, y, s=26, marker=markers[r["seq"]], c="0.72",
               edgecolors="0.5", linewidths=0.4, zorder=2)

# highlighted fight1 operating points
hi = {r["k"]: xy(r) for r in rows if r["seq"] == "fight1"}
p_k0, p_knee, p_k1 = hi[0.0], hi[0.05], hi[1.0]
ax.scatter(*p_k0,   s=150, marker="^", c="#d62728", edgecolors="k",
           zorder=6, label="fight1 $k{=}0$ (near-zero reg.)")
ax.scatter(*p_knee, s=320, marker="*", c="#ffb400",
           edgecolors="k", zorder=7, label="fight1 $k{=}0.05$ (pareto_v0 knee)")
ax.scatter(*p_k1,   s=150, marker="X", c="#1f77b4", edgecolors="k",
           zorder=6, label="fight1 $k{=}1.0$ (round-2 default)")
# dominance arrow: knee -> k=1.0
ax.annotate("", xy=p_k1, xytext=p_knee,
            arrowprops=dict(arrowstyle="->", color="0.35", lw=1.3, ls="--"), zorder=4)

# --- annotations placed to clear the lower-right legend and each other ---
ax.annotate("over-regularization trap:\n$k{=}1.0$ dominated on BOTH axes\n"
            "(worse skate AND worse tracking)",
            xy=p_k1, xytext=(21.5, 24.0), fontsize=8, color="#1f77b4",
            ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0))
ax.annotate("knee: min skate,\nsmall tracking cost",
            xy=p_knee, xytext=(9.0, 15.5), fontsize=8, color="#b8860b",
            ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="#b8860b", lw=1.0))
ax.annotate("$k{=}0$: best tracking,\nyet worse skate than knee",
            xy=p_k0, xytext=(12.0, 4.2), fontsize=8, color="#d62728",
            ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))

ax.set_xlabel("foot skate (cm/s), lower is better")
ax.set_ylabel("tracking error vs. B1 (mm), lower is better")
ax.set_title("Fidelity vs. consistency Pareto sweep\n"
             "(Unitree G1, 8 $k$ values $\\times$ 3 LAFAN1 seq.)", fontsize=10)
ax.set_xlim(7, 44)
ax.set_ylim(-1.5, 27)
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5, loc="lower right", framealpha=0.95)

fig.tight_layout()
for d in [os.path.join(ROOT, "overleaf", "figures"),
          os.path.join(ROOT, "paper", "figures")]:
    fig.savefig(os.path.join(d, "fig1_pareto_frontier.png"), dpi=200)
    fig.savefig(os.path.join(d, "fig1_pareto_frontier.pdf"))
    print("wrote", d)
