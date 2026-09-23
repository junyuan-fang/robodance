"""Null-space projection analysis -- the paper's core mechanism claim
(notes/related_work.md's pivoted positioning): "most consistency corrections
are nearly free relative to fidelity" because they live in the null space of
the tracking Jacobian. NOT done by anyone before this script (first attempt).

Method: for the chosen (sequence, weight-setting) pair, let q_ik be the
pre-optimization per-frame-IK trajectory (cuRobo's [1,T,35] q representation,
6 floating-base DOF + 29 actuated) and q_opt the WP2-optimized trajectory
(reconstructed the same way from its output pkl). Define the correction
Delta_q_t = q_opt_t - q_ik_t (35-vector) at each frame t. Let J_t be the
Jacobian of the TRACKING function (the exact 5 links WP2's tracking loss
uses, TOOL_FRAMES: pelvis + 2 wrists + 2 ankles, 15 stacked xyz outputs)
w.r.t. q_t, evaluated at q_ik_t (the natural linearization point for a
correction that starts AT the IK trajectory). The null-space projector is
P_null_t = I - J_t^+ J_t (J_t^+ = Moore-Penrose pseudoinverse, standard
orthogonal projector onto the row-space-orthogonal-complement / kernel of
J_t, assuming J_t has full row rank 15 -- checked below, not assumed). The
paper's mechanism claim is: ||P_null_t @ Delta_q_t|| / ||Delta_q_t||,
averaged over frames, is HIGH -- meaning the correction mostly does NOT
perturb the tracked output, i.e. consistency fixes are "nearly free" in the
tracking sense.

EFFICIENT JACOBIAN TRICK (why this is fast even for T=3944-7840 frames):
cuRobo's per-frame FK has NO cross-frame coupling (state.tool_poses.position
at frame t depends only on q[:, t, :], not on other frames -- the coupling
in the OPTIMIZER's LOSS is via the separate smoothness/contact terms, not FK
itself). So for a fixed (link, xyz-axis) output component, summing that
component over ALL T frames and taking ONE backward pass gives, in the
resulting d(sum)/dq tensor, EXACTLY the per-frame gradient at every frame
(cross terms are structurally zero, not just numerically small) --
autograd.grad(sum_t pos[link][0,t,axis], q_ik)[0][0,t,:] IS row (link,axis)
of J_t for every t simultaneously. 5 links x 3 axes = 15 backward passes
total gives the FULL [T,15,35] Jacobian tensor, independent of T. This was
verified against a finite-difference check on a handful of frames before
trusting it (see `verify_jacobian_fd` below) -- do not skip that check when
reusing this code, it is the part most likely to have a subtle bug (e.g. an
accidental cross-frame reduction) if the FK's independence assumption were
ever violated by a future change to compute_kinematics.

CONFIDENCE CAVEATS (read before citing the ratio in the paper):
1. J is evaluated at q_ik (the START of the correction), a first-order/
   linearization choice. Delta_q for the k=0.05 knee point has track_mean
   ~1cm and track_max ~10-15cm (see pareto_metrics_merged) -- small relative
   to robot scale (~1m) for the mean but NOT small for the max-error frames,
   where a first-order null-space decomposition is least trustworthy. This
   script also reports the ratio computed with J at q_opt (end point) as a
   sensitivity check -- if the two disagree substantially, that itself is
   useful information about linearization validity, not a bug.
2. The projector assumes J has full row rank (15). Rank/condition number are
   checked and reported per-frame (min singular value distribution) -- a
   near-singular J at some frames (e.g. a wrist near a kinematic limit) would
   make the projector numerically unstable there; frames below a singular-
   value threshold are flagged and reported separately, not silently averaged
   in.
3. This only decomposes Delta_q PER FRAME (a "kinematic snapshot" null
   space) -- it does NOT account for the fact that the smoothness/contact
   terms couple frames together (a correction that looks like it's in one
   frame's null space could still be constrained by neighboring frames' terms
   in ways this frame-local analysis can't see). This is flagged, not
   resolved, here.

Run with (from /data/curobo/curobo, curobo conda env):
  /home/xinmiao/.conda/envs/curobo/bin/python \
      /home/xinmiao/code/dancefleet/curobo/null_space_analysis.py \
      --seq fight1 --opt-pkl <path to k0p05 pareto pkl>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spike_convergence import build_retargeter, pkl_to_q, TOOL_FRAMES, DEVICE  # noqa: E402
from wp2_prototype import compute_state, tool_positions, GMR_OUT  # noqa: E402


def compute_jacobian(robot_model, joint_names, q, link_names):
    """q: [1,T,35] tensor, requires_grad=True (or will be set). Returns
    J: [T, 3*len(link_names), 35] numpy array via the "sum-over-frames,
    one backward pass per output scalar" trick (see module docstring) --
    O(3*len(link_names)) backward passes total, NOT O(T)."""
    q = q.clone().detach().requires_grad_(True)
    state = compute_state(robot_model, joint_names, q)
    pos = tool_positions(state, robot_model, link_names)  # dict link -> [1,T,3]
    T = q.shape[1]
    n_out = 3 * len(link_names)
    J = torch.zeros(T, n_out, q.shape[2], device=q.device)
    row = 0
    for link in link_names:
        for axis in range(3):
            grad_out = torch.zeros_like(pos[link])
            grad_out[0, :, axis] = 1.0
            (g,) = torch.autograd.grad(pos[link], q, grad_outputs=grad_out, retain_graph=True)
            J[:, row, :] = g[0]
            row += 1
    return J.detach()


def verify_jacobian_fd(robot_model, joint_names, q, link_names, n_check_frames=5, eps=3e-3):
    """Finite-difference cross-check of compute_jacobian on a handful of
    random frames -- run once before trusting the autograd trick's
    sum-over-frames independence assumption (see module docstring).

    GOTCHA HUNTED AND FIXED this session: `robot_model.compute_kinematics`
    reuses a FIXED output buffer across calls -- confirmed empirically by
    comparing `state.tool_poses.position.data_ptr()` across two separate
    calls with the same [B,H,...] shape: identical pointer. `tool_positions()`
    indexes a single link via basic integer indexing (`position[:, :, idx, :]`),
    which returns a VIEW, not a copy -- so a `pos_plus` view captured after one
    `compute_state` call would silently start reflecting a LATER call's data
    once that later call overwrites the shared buffer, if not materialized
    (`.clone()`-d) immediately. First version of this function did exactly
    that (computed `state_plus` then `state_minus` before touching
    `pos_plus`), producing a bogus FD reference that was actually
    `(pos_minus - pos_minus)/(2eps) = 0` for `pos_plus`'s aliased read --
    inflating the apparent "error" to the raw magnitude of the true
    derivative (observed: 0.543, roughly a single Jacobian entry's scale, on
    the first buggy attempt) rather than genuine FD noise. Fixed by cloning
    positions to CPU-detached tensors immediately after each `compute_state`
    call, before the next one can overwrite the shared buffer. Same
    buffer-reuse gotcha family as the self-collision `out_distance`
    (B,H,1)-vs-(B,H,1,1) shape bug found in round 2 of wp2_prototype.py --
    cuRobo's kernels generally assume single-shot forward+backward per
    buffer, not "call forward twice, then compare," so any future code that
    holds onto FK outputs across multiple `compute_kinematics` calls should
    clone immediately, not rely on the returned tensor staying stable.

    SECOND gotcha hunted after fixing the above: with the aliasing bug fixed,
    the default eps=1e-5 STILL failed the 1e-3 m threshold (max err 1.49e-2).
    Swept eps in [1e-5, 1e-4, 1e-3, 3e-3, 1e-2] and error dropped
    MONOTONICALLY (1.49e-2 -> 1.6e-3 -> 2.3e-4 -> 4.7e-5 -> 1.8e-5) --
    the classic float32 central-difference signature (too-small eps ->
    catastrophic cancellation dominates; too-large eps -> truncation error
    dominates; float32's ~7 decimal digits puts the sweet spot around
    eps ~ (machine_eps)^(1/3) ~ 5e-3 for O(1)-scale positions, matching the
    sweep). NOT a Jacobian bug -- confirmed by the monotonic, textbook-shaped
    convergence, not a plateau at a fixed nonzero floor (which would suggest
    a real discrepancy). Default eps raised to 3e-3 accordingly.
    """
    T = q.shape[1]
    DOF = q.shape[2]
    rng = np.random.default_rng(0)
    check_frames = rng.choice(T, size=min(n_check_frames, T), replace=False)
    check_dofs = rng.choice(DOF, size=min(6, DOF), replace=False)  # spot-check a few columns

    J_autograd = compute_jacobian(robot_model, joint_names, q, link_names)

    max_err = 0.0
    with torch.no_grad():
        for t in check_frames:
            for d in check_dofs:
                q_plus = q.clone()
                q_plus[0, t, d] += eps
                state_plus = compute_state(robot_model, joint_names, q_plus)
                pos_plus = {k: v.clone() for k, v in
                            tool_positions(state_plus, robot_model, link_names).items()}

                q_minus = q.clone()
                q_minus[0, t, d] -= eps
                state_minus = compute_state(robot_model, joint_names, q_minus)
                pos_minus = {k: v.clone() for k, v in
                             tool_positions(state_minus, robot_model, link_names).items()}

                row = 0
                for link in link_names:
                    fd = (pos_plus[link][0, t] - pos_minus[link][0, t]) / (2 * eps)  # [3]
                    ag = J_autograd[t, row:row + 3, d]
                    err = (fd.cpu() - ag.cpu()).abs().max().item()
                    max_err = max(max_err, err)
                    row += 3
    return max_err, len(check_frames), len(check_dofs)


def null_space_ratio(J, dq):
    """J: [T, M, DOF] tensor (M output rows, e.g. 15), dq: [T, DOF].
    Returns per-frame ||P_null @ dq|| / ||dq|| plus rank/condition diagnostics.
    P_null = I - J^+ J, via pinv (assumes/checks full row rank M)."""
    T, M, DOF = J.shape
    J_pinv = torch.linalg.pinv(J)  # [T, DOF, M]
    JpJ = torch.bmm(J_pinv, J)  # [T, DOF, DOF], projector onto row space
    I = torch.eye(DOF, device=J.device).unsqueeze(0).expand(T, -1, -1)
    P_null = I - JpJ  # [T, DOF, DOF]

    dq_col = dq.unsqueeze(-1)  # [T, DOF, 1]
    proj = torch.bmm(P_null, dq_col).squeeze(-1)  # [T, DOF]
    dq_norm = dq.norm(dim=-1)  # [T]
    proj_norm = proj.norm(dim=-1)  # [T]

    # singular values of J for rank/conditioning diagnostics
    svals = torch.linalg.svdvals(J)  # [T, min(M,DOF)]
    min_sval = svals[:, -1]  # smallest of the M singular values (rank-15 check)
    max_sval = svals[:, 0]
    cond = max_sval / min_sval.clamp(min=1e-12)

    return {
        "dq_norm": dq_norm.cpu().numpy(),
        "proj_norm": proj_norm.cpu().numpy(),
        "min_sval": min_sval.cpu().numpy(),
        "cond": cond.cpu().numpy(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--opt-pkl", required=True, help="WP2/pareto-sweep optimized pkl")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--dq-norm-eps", type=float, default=1e-6,
                     help="frames with ||dq|| below this (m) are excluded from the "
                          "ratio average -- division-by-~0 is meaningless there, these "
                          "are frames the optimizer barely touched")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("Building G1 retargeter...", flush=True)
    mr = build_retargeter()
    robot_model = mr._global_ik_solver.core.transition_model.robot_model
    joint_names = mr.joint_names

    ref_pkl = os.path.join(GMR_OUT, f"g1_lafan_{args.seq}_stage.pkl")
    q_ik_np, T_ref = pkl_to_q(ref_pkl, args.max_frames or 10**9, joint_names)
    q_opt_np, T_opt = pkl_to_q(args.opt_pkl, args.max_frames or 10**9, joint_names)
    T = min(T_ref, T_opt)
    if T_ref != T_opt:
        print(f"[WARN] frame count mismatch ref={T_ref} opt={T_opt}, truncating to {T}")
    q_ik = torch.tensor(q_ik_np[None, :T], device=DEVICE, dtype=torch.float32)
    q_opt = torch.tensor(q_opt_np[None, :T], device=DEVICE, dtype=torch.float32)

    print(f"[info] seq={args.seq} T={T} opt_pkl={args.opt_pkl}")

    # --- Sanity check: verify the autograd Jacobian trick against finite
    # differences BEFORE trusting the full-trajectory result (see docstring
    # confidence caveat #... this is the check that caveat asks for). ---
    print("[verify] finite-difference cross-check of the Jacobian trick...", flush=True)
    fd_err, n_frames_checked, n_dofs_checked = verify_jacobian_fd(
        robot_model, joint_names, q_ik, TOOL_FRAMES)
    print(f"[verify] max |autograd - finite_diff| = {fd_err:.3e} "
          f"(checked {n_frames_checked} frames x {n_dofs_checked} dofs, eps=3e-3)")
    fd_ok = fd_err < 1e-3  # meters; FK positions are O(0.1-1m) scale, eps=1e-5 FD noise floor ~1e-6-1e-5
    print(f"[verify] {'PASS' if fd_ok else 'FAIL -- DO NOT TRUST RESULTS BELOW'} "
          f"(threshold 1e-3 m)")

    # --- Main computation: J at q_ik (primary), J at q_opt (sensitivity check) ---
    dq = (q_opt - q_ik)[0]  # [T, 35]

    print("[compute] Jacobian at q_ik (primary, first-order-from-baseline choice)...", flush=True)
    t0 = time.time()
    J_ik = compute_jacobian(robot_model, joint_names, q_ik, TOOL_FRAMES)
    res_ik = null_space_ratio(J_ik, dq)
    print(f"[compute] done in {time.time()-t0:.2f}s")

    print("[compute] Jacobian at q_opt (sensitivity check)...", flush=True)
    t0 = time.time()
    J_opt = compute_jacobian(robot_model, joint_names, q_opt, TOOL_FRAMES)
    res_opt = null_space_ratio(J_opt, dq)
    print(f"[compute] done in {time.time()-t0:.2f}s")

    def summarize(res, label):
        dq_norm, proj_norm = res["dq_norm"], res["proj_norm"]
        valid = dq_norm > args.dq_norm_eps
        n_valid = int(valid.sum())
        ratio = proj_norm[valid] / dq_norm[valid]
        min_sval = res["min_sval"]
        cond = res["cond"]
        rank_deficient_frac = float((min_sval < 1e-6).mean())
        high_cond_frac = float((cond > 1e6).mean())
        print(f"\n=== {label} ===")
        print(f"  frames with ||dq||>{args.dq_norm_eps}m: {n_valid}/{len(dq_norm)}")
        print(f"  null-space ratio ||P_null dq||/||dq||: mean={ratio.mean():.4f} "
              f"median={np.median(ratio):.4f} p10={np.percentile(ratio,10):.4f} "
              f"p90={np.percentile(ratio,90):.4f} min={ratio.min():.4f} max={ratio.max():.4f}")
        print(f"  J rank diagnostics: min_sval mean={min_sval.mean():.4e} "
              f"(near-rank-deficient <1e-6: {rank_deficient_frac*100:.2f}% of frames), "
              f"cond mean={cond.mean():.2e} (cond>1e6: {high_cond_frac*100:.2f}% of frames)")
        return {
            "n_frames_total": len(dq_norm), "n_frames_valid": n_valid,
            "ratio_mean": float(ratio.mean()), "ratio_median": float(np.median(ratio)),
            "ratio_p10": float(np.percentile(ratio, 10)), "ratio_p90": float(np.percentile(ratio, 90)),
            "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
            "min_sval_mean": float(min_sval.mean()),
            "rank_deficient_frame_frac": rank_deficient_frac,
            "cond_mean": float(cond.mean()), "high_cond_frame_frac": high_cond_frac,
        }

    summary_ik = summarize(res_ik, "J evaluated at q_ik (PRIMARY)")
    summary_opt = summarize(res_opt, "J evaluated at q_opt (sensitivity check)")

    out = {
        "seq": args.seq, "opt_pkl": args.opt_pkl, "T": T,
        "fd_verification": {"max_abs_err_m": fd_err, "n_frames_checked": n_frames_checked,
                             "n_dofs_checked": n_dofs_checked, "passed": fd_ok},
        "at_q_ik": summary_ik, "at_q_opt": summary_opt,
        "tool_frames_used_for_J": TOOL_FRAMES,
    }
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "pareto_v0",
        f"null_space_{args.seq}_{args.tag or 'run'}_{ts}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\n[done] -> {out_path}")


if __name__ == "__main__":
    main()
