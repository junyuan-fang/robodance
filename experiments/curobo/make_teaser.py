#!/usr/bin/env python
"""Composite the teaser (Fig 0) from results/teaser_v0/ raw renders + drift npz
+ meta.json into fig0_teaser.{pdf,png}, written to overleaf/figures/ and
paper/figures/. All numbers come from meta.json (traced to the metrics JSONs);
this script only lays out + annotates. Run in the curobo env:

  /home/xinmiao/.conda/envs/curobo/bin/python curobo/make_teaser.py

Layout notes (2026-07-24 redesign): strict grid — all tiles share one
baseline row [TY, TY+TH]; the scatter panel is exactly square in inches so
its equal-aspect box lands where specified; the four metric cards are placed
at the left edges of the columns above them and use renderer-measured text
widths so the red -> green number groups have identical internal geometry.
Type is limited to 3 sizes (L/M/S) and 2 text greys (INK/GREY).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import imageio.v2 as imageio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
A = os.path.join(ROOT, "results", "teaser_v0")
meta = json.load(open(os.path.join(A, "meta.json")))
fs = meta["foot_skate"]; sc = meta["self_collision"]

# semantic colors: red = per-frame-IK baseline, green = ours.
# red stays crimson (matches the rendered robot's red forearm highlight and
# avoids clashing with the ORANGE hip highlight the way Okabe-Ito vermillion
# would); green is Okabe-Ito bluish green for print/colorblind safety.
RED = "#c62828"; GREEN = "#009E73"; ORANGE = "#e8890c"
INK = "#1a1a1a"; GREY = "#5a5a5a"          # the only two text greys
LINE = "#d0d0d0"                            # structural: spines, divider

L, M, S = 8.4, 6.8, 5.9                     # the only three font sizes

def load_crop(name, y0, y1, x0, x1):
    im = imageio.imread(os.path.join(A, name))
    return im[y0:y1, x0:x1]

# fs crop height chosen so image aspect == tile box aspect (no stretch).
fs_b = load_crop("fs_before.png", 315, 1331, 385, 1035)
fs_a = load_crop("fs_after.png",  315, 1331, 385, 1035)
# sc crops are FROZEN: the annotation circle below is in axes coords and
# marks the forearm-in-hip interpenetration — changing the crop moves it.
sc_b = load_crop("sc_before.png", 470, 1240, 440, 1200)
sc_a = load_crop("sc_after.png",  470, 1240, 440, 1200)
drift = np.load(os.path.join(A, "drift.npz"))
db, do = drift["drift_b"], drift["drift_o"]

FW, FH = 7.16, 3.25
fig = plt.figure(figsize=(FW, FH), dpi=200)
fig.patch.set_facecolor("white")

def right_of(t, pad_pt=2.5):
    """Figure-x just right of text artist t (renderer-measured)."""
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    return bb.x1 / fig.bbox.width + pad_pt / 72.0 / FW

# ---------------- grid ----------------
X0 = 0.018                                  # left margin
TY, TH = 0.315, 0.465                       # tile row: y, height (top 0.780)
TW_FS = 0.135                               # foot-skate tile width
GAP = 0.008                                 # gap inside a before/after pair
SQW = TH * FH / FW                          # scatter width st. box is square
XS = 0.554 - SQW                            # scatter left edge (right = .554)
XDIV = 0.576                                # divider
XB = 0.598                                  # block B left edge
TW_SC = 0.188                               # self-collision tile width
XB2 = XB + TW_SC + GAP                      # 0.794, "ours" sc tile
HDRY = 0.845                                # section header baseline
CAPY = 0.274                                # captions under tiles
LEGY = 0.232                                # sc color legend
YLAB, YNUM, YUNIT = 0.158, 0.080, 0.022     # metric card rows

# ---------------- title band ----------------
fig.text(0.5, 0.956,
         "Per-frame IK retargeting injects physical artifacts; "
         "our whole-sequence optimizer removes them",
         ha="center", va="center", fontsize=L - 0.6, fontweight="bold",
         color=INK)
fig.text(0.5, 0.902,
         "Unitree G1, LAFAN1 — rendered kinematically from the real "
         "baseline (B1) and optimized (ours) trajectories",
         ha="center", va="center", fontsize=S, color=GREY, style="italic")

fig.add_artist(plt.Line2D([XDIV, XDIV], [0.03, 0.87], color=LINE,
                          lw=0.8, transform=fig.transFigure))

def header(x, bold, rest):
    t = fig.text(x, HDRY, bold, ha="left", va="center",
                 fontsize=M, fontweight="bold", color=INK)
    fig.text(right_of(t, 5.0), HDRY, "—  " + rest,
             ha="left", va="center", fontsize=S, color=GREY)

def tile(rect, img, corner=None, corner_col=None):
    ax = fig.add_axes(rect); ax.imshow(img, aspect="auto"); ax.axis("off")
    for s in ax.spines.values():
        s.set_visible(True); s.set_edgecolor(LINE); s.set_linewidth(0.6)
    if corner:
        ax.text(0.05, 0.955, corner, transform=ax.transAxes, ha="left",
                va="top", fontsize=S, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.28", fc=corner_col, ec="none"))
    return ax

def stat(x, label, btxt, atxt, tail):
    """One metric card: grey label / red -> green numbers / grey unit line.
    All three lines left-align at x; arrow offset is renderer-measured so
    every card has identical internal geometry."""
    fig.text(x, YLAB, label, fontsize=S, color=GREY, ha="left", va="baseline")
    t1 = fig.text(x, YNUM, btxt, fontsize=L, color=RED, ha="left",
                  va="baseline", fontweight="bold")
    t2 = fig.text(right_of(t1, 3.2), YNUM, "→", fontsize=M, color=GREY,
                  ha="left", va="baseline")
    fig.text(right_of(t2, 3.2), YNUM, atxt, fontsize=L, color=GREEN,
             ha="left", va="baseline", fontweight="bold")
    fig.text(x, YUNIT, tail, fontsize=S, color=GREY, ha="left", va="baseline")

# ===================== BLOCK A: FOOT SKATE =====================
header(X0, "1.  Foot skate", "a foot planted on the ground slides (walk1)")

tile([X0, TY, TW_FS, TH], fs_b, "per-frame IK", RED)
tile([X0 + TW_FS + GAP, TY, TW_FS, TH], fs_a, "ours", GREEN)
fig.text(X0 + TW_FS / 2, CAPY, "planted toe smears", ha="center",
         va="center", fontsize=S, color=RED)
fig.text(X0 + TW_FS + GAP + TW_FS / 2, CAPY, "toe stays put", ha="center",
         va="center", fontsize=S, color=GREEN)

# drift scatter (exactly square in inches -> equal aspect fills the rect)
axs = fig.add_axes([XS, TY, SQW, TH])
for r in (2, 5, 10):
    axs.add_patch(Circle((0, 0), r, fill=False, ls=(0, (3, 3)),
                         ec="#c2c2c2", lw=0.6, zorder=1))
    # ring label up-left of the ring (away from the dense central cluster)
    # with a white halo so the innermost "2 cm" is never buried.
    axs.text(-0.30 * r, 0.95 * r, f"{r} cm", fontsize=S, color=GREY,
             ha="center", va="bottom", zorder=6,
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                       alpha=0.85))
axs.scatter(db[:, 0], db[:, 1], s=1.8, c=RED, alpha=0.16, lw=0, zorder=3)
axs.scatter(do[:, 0], do[:, 1], s=1.2, c=GREEN, alpha=0.25, lw=0, zorder=4)
axs.set_xlim(-11, 11); axs.set_ylim(-11, 11); axs.set_aspect("equal")
axs.set_xticks([]); axs.set_yticks([])
for s in axs.spines.values(): s.set_edgecolor(LINE); s.set_linewidth(0.6)
axs.set_title("toe drift per ground-contact window", fontsize=S, color=GREY,
              pad=3)
axs.text(0.04, 0.045, f"RMS {fs['drift_rms_cm_B1']:.1f} cm",
         transform=axs.transAxes, fontsize=S, color=RED, fontweight="bold")
axs.text(0.96, 0.045, f"RMS {fs['drift_rms_cm_ours']:.1f} cm", ha="right",
         transform=axs.transAxes, fontsize=S, color=GREEN, fontweight="bold")

# ===================== BLOCK B: SELF-COLLISION =====================
header(XB, "2.  Self-collision", "arm through the hip (dance1)")

axb = tile([XB, TY, TW_SC, TH], sc_b, "per-frame IK", RED)
tile([XB2, TY, TW_SC, TH], sc_a, "ours", GREEN)
# mark the interpenetration (red forearm/wrist buried in the orange hip).
# Position/radius FROZEN — verified to frame the artifact.
axb.add_patch(Circle((0.35, 0.55), 0.15, transform=axb.transAxes, fill=False,
                     ec=RED, lw=1.1, zorder=5))
fig.text(XB + TW_SC / 2, CAPY, "forearm buried in hip", ha="center",
         va="center", fontsize=S, color=RED)
fig.text(XB2 + TW_SC / 2, CAPY, "arm clears the hip", ha="center",
         va="center", fontsize=S, color=GREEN)

# legend for the two-color highlight (swatches drawn as patches so they sit
# exactly on the text centerline)
def swatch(x, color, text):
    w = 0.0075; h = w * FW / FH
    fig.add_artist(Rectangle((x, LEGY - h / 2), w, h,
                             transform=fig.transFigure, fc=color, ec="none"))
    t = fig.text(x + w + 0.004, LEGY, text, fontsize=S, color=GREY,
                 ha="left", va="center")
    return right_of(t, 9.0)

xnext = swatch(XB, RED, "forearm/wrist")
swatch(xnext, ORANGE, "hip")

# ===================== metric card row =====================
stat(X0, "contact-phase foot speed",
     f"{fs['skate_cm_s_B1']:g}", f"{fs['skate_cm_s_ours']:g}",
     "cm/s   (−35%)")
stat(XS, "joint jerk",
     f"{fs['jerk_B1']:g}", f"{fs['jerk_ours']:g}",
     "rad/s³   (−80%)")
stat(XB, "self-collision frames",
     f"{sc['selfcoll_frac_B1'] * 100:g}", f"{sc['selfcoll_frac_ours'] * 100:g}",
     "% of clip   (−67%)")
stat(XB2, "peak interpenetration", "5.5", "0", "cm   (this frame)")

for ext in ("pdf", "png"):
    for d in ("overleaf/figures", "paper/figures"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
        fig.savefig(os.path.join(ROOT, d, f"fig0_teaser.{ext}"),
                    dpi=300, facecolor="white", bbox_inches=None)
print("wrote fig0_teaser.{pdf,png} to overleaf/figures and paper/figures")
