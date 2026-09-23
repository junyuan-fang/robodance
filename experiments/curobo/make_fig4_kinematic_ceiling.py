#!/usr/bin/env python
"""Fig. (kinematic ceiling / hero): the unifying null-space contrast, v3.

Redesign after PI review ("looks bad / unreadable"):
 (a) TWO rows only, both honestly sharing one axis ("fraction lying in the
     tracking null space ker J"): the optimizer's ARTIFACT cleanup (0.80-0.93,
     12 robots) vs the DYNAMICS repair direction (CoM controllability 0.021 /
     friction-feasibility gradient 0.022).  Background half-tints teach the
     axis: left = coupled to tracking (costs fidelity), right = free.
 (b) Only REAL bars.  H1's quarantined ZMP is a small "n/a" note, NOT a
     full-height hatched bar (the old one read as a 100% value).

Data: results/oracle_v0/{mechanism.json,comparison.json},
results/nullspace_floor/floor_summary.json.
Palette: Okabe-Ito. Env: curobo python.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/xinmiao/code/dancefleet"
mech = json.load(open(f"{ROOT}/results/oracle_v0/mechanism.json"))
comp = json.load(open(f"{ROOT}/results/oracle_v0/comparison.json"))
floor = json.load(open(f"{ROOT}/results/nullspace_floor/floor_summary.json"))

# ---- Panel (a) data ----
obs = [r["r_obs"] for r in floor["robots"]]
art_mean = float(np.mean(obs))                      # ~0.883
art_lo, art_hi = float(min(obs)), float(max(obs))   # 0.801, 0.931
com_ctrl = float(np.mean([m["com_ctrl_nullspace_frac_track5"] for m in mech]))  # 0.021
fric_grad = float(np.mean([m["friction_grad_nullspace_frac"] for m in mech]))   # 0.022

# ---- Panel (b) data ----
def pct(robot, seq, metric):
    for r in comp:
        if r["robot"] == robot and r["seq"] == seq:
            return r["pct_captured_kinematically"][metric]
    raise KeyError((robot, seq, metric))

cells = ["G1\ndance", "G1\nfight", "H1\ndance", "H1\nfight"]
fric_vals = [pct("unitree_g1", "dance1", "friction_slip_frac"),
             pct("unitree_g1", "fight1", "friction_slip_frac"),
             pct("unitree_h1", "dance1", "friction_slip_frac"),
             pct("unitree_h1", "fight1", "friction_slip_frac")]
zmp_vals = {0: pct("unitree_g1", "dance1", "zmp_out_of_support_frac"),
            1: pct("unitree_g1", "fight1", "zmp_out_of_support_frac")}

# ---- Okabe-Ito palette ----
BLUE   = "#0072B2"
VERM   = "#D55E00"
GREEN  = "#009E73"
ORANGE = "#E69F00"
GREY   = "#7A7A7A"
DARK   = "#2B2B2B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#444444",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.dpi": 150,
})

fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.1, 3.2),
                               gridspec_kw={"width_ratios": [1.38, 1.0],
                                            "wspace": 0.50})

# ================= PANEL (a): where corrections live w.r.t. tracking =========
y_art, y_dyn = 1.62, 0.62
YLIM = (0.0, 2.55)

# background half-tints that TEACH the axis
axL.axvspan(0.0, 0.5, color=VERM, alpha=0.05, zorder=0)
axL.axvspan(0.5, 1.0, color=BLUE, alpha=0.05, zorder=0)
axL.text(0.25, 2.40, "coupled to tracking\n= costs fidelity", ha="center",
         va="top", fontsize=7.6, color=VERM, style="italic", linespacing=1.05)
axL.text(0.75, 2.40, "in the null space\n= free, invisible to tracking",
         ha="center", va="top", fontsize=7.6, color=BLUE, style="italic",
         linespacing=1.05)
axL.axvline(0.5, color=GREY, ls=(0, (1, 2.2)), lw=0.8, zorder=1)

DOT = dict(markeredgecolor="white", markeredgewidth=0.9, zorder=5)

# --- row 1: artifact cleanup (what our optimizer changes) ---
axL.plot([art_lo, art_hi], [y_art, y_art], color=BLUE, lw=3.4,
         solid_capstyle="butt", zorder=3)
for xc in (art_lo, art_hi):
    axL.plot([xc, xc], [y_art - 0.10, y_art + 0.10], color=BLUE, lw=1.8, zorder=3)
axL.plot(art_mean, y_art, "o", color=BLUE, ms=9, **DOT)
axL.annotate(f"{art_lo:.2f}–{art_hi:.2f} across 12 robots",
             xy=(art_mean, y_art), xytext=(art_mean - 0.02, y_art + 0.30),
             ha="center", fontsize=8.3, color=DARK)
axL.text(art_mean, y_art - 0.33, "nearly free", ha="center", va="top",
         fontsize=8.6, color=BLUE, fontweight="bold")

# --- row 2: dynamics repair direction (what the oracle must change) ---
axL.plot([0, max(com_ctrl, fric_grad)], [y_dyn, y_dyn], color=VERM, lw=2.0,
         solid_capstyle="round", zorder=2)
axL.plot(com_ctrl, y_dyn, "o", color=VERM, ms=7.5, **DOT)
axL.plot(fric_grad, y_dyn, "o", color=VERM, ms=7.5, **DOT)
axL.annotate("0.021 / 0.022", xy=(fric_grad, y_dyn),
             xytext=(0.115, y_dyn + 0.30), ha="left", fontsize=8.3, color=DARK,
             arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7,
                             shrinkA=0, shrinkB=2))
axL.text(0.115, y_dyn - 0.05, "≈98% coupled: fixable only by\ntrading tracking fidelity",
         ha="left", va="top", fontsize=8.6, color=VERM, fontweight="bold",
         linespacing=1.1)

axL.set_yticks([y_art, y_dyn])
axL.set_yticklabels(["Artifact cleanup\n(jerk, skate,\nself-collision)",
                     "Dynamics repair\n(CoM / friction\nfeasibility)"],
                    fontsize=8.4, linespacing=1.05)
axL.tick_params(axis="y", length=0)
axL.set_xlim(0, 1.0)
axL.set_ylim(*YLIM)
axL.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axL.set_xlabel("fraction lying in the tracking null space $\\ker J$",
               fontsize=8.8)
axL.set_title("(a)  Cleanup lives in $\\ker J$; dynamics repair does not",
              fontsize=9.6, fontweight="bold", pad=7)
for s in ("top", "right", "left"):
    axL.spines[s].set_visible(False)

# ============ PANEL (b): % of feasibility gain captured for free =============
x = np.arange(len(cells))
w = 0.36

axR.axhline(0.5, color=GREY, ls=(0, (1, 2.2)), lw=0.8, zorder=1)
axR.text(3.62, 0.515, "half the gain", fontsize=7.2, color=GREY,
         style="italic", ha="right", va="bottom")

axR.bar(x - w / 2, fric_vals, w, color=GREEN, edgecolor="white", linewidth=0.6,
        zorder=3, label="friction-cone")
for xi, v in zip(x - w / 2, fric_vals):
    axR.text(xi, v + 0.02, f"{round(v * 100)}%", ha="center", va="bottom",
             fontsize=8.2, color=DARK, fontweight="bold")

for i, zv in zmp_vals.items():
    axR.bar(i + w / 2, zv, w, color=ORANGE, edgecolor="white", linewidth=0.6,
            zorder=3, label="balance / ZMP" if i == 0 else None)
    axR.text(i + w / 2, zv + 0.02, f"{round(zv * 100)}%", ha="center",
             va="bottom", fontsize=8.2, color=DARK, fontweight="bold")

# H1 ZMP quarantined -> small honest "n/a", NOT a bar
for i in (2, 3):
    axR.text(i + w / 2, 0.022, "n/a", ha="center", va="bottom", fontsize=7.6,
             color=GREY, style="italic")
axR.text(2.5 + w / 2, -0.155, "H1 ZMP quarantined (Table IV)", ha="center",
         va="top", fontsize=6.8, color=GREY, style="italic")

axR.set_xticks(x)
axR.set_xticklabels(cells, fontsize=8.5)
axR.set_xlim(-0.6, 3.7)
axR.tick_params(axis="x", length=0)
axR.set_ylim(0, 1.12)
axR.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axR.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=8)
axR.set_ylabel("% of the oracle's feasibility gain\ncaptured by kinematics alone",
               fontsize=8.8)
axR.set_title("(b)  Most of the friction gain is free",
              fontsize=9.6, fontweight="bold", pad=7)
axR.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.015), frameon=False,
           fontsize=7.6, handlelength=1.1, handletextpad=0.5,
           labelspacing=0.35, borderaxespad=0.0)
for s in ("top", "right"):
    axR.spines[s].set_visible(False)

fig.subplots_adjust(left=0.150, right=0.985, top=0.885, bottom=0.185)
for d in (f"{ROOT}/overleaf/figures", f"{ROOT}/paper/figures"):
    os.makedirs(d, exist_ok=True)
    fig.savefig(f"{d}/fig4_kinematic_ceiling.pdf", bbox_inches="tight")
    fig.savefig(f"{d}/fig4_kinematic_ceiling.png", bbox_inches="tight", dpi=330)

print("(a) artifact mean/lo/hi:", round(art_mean, 3), round(art_lo, 3), round(art_hi, 3))
print("(a) com_ctrl:", round(com_ctrl, 4), " fric_grad:", round(fric_grad, 4))
print("(b) friction %:", [round(v * 100) for v in fric_vals])
print("(b) zmp %:", {k: round(v * 100) for k, v in zmp_vals.items()})
print("saved fig4_kinematic_ceiling.{pdf,png}")
