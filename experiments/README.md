# dancefleet experiments — GPU-batched kinematic trajectory optimisation for a 12-robot humanoid fleet

Everything behind the numbers in `../paper/`. Read `PROJECT_LOG.md` first (executive summary at the top).

| Folder | Content |
|---|---|
| `curobo/` | the optimiser and every experiment driver: `null_space_fleet.py` / `run_null_space_fleet.py` (12-robot LAFAN1), `run_null_space_amass.py` + `amass_*.py` (AMASS/ACCAD generalisation), `pareto_sweep_g1.py` (weight sweep), `ablation_v1_g1.py`, `nullspace_floor_analysis.py` (ker(J) projection + random floor), `kinodynamic_oracle*.py` + `oracle_*.py` (kinematic ceiling), `physics_rollout*.py`, `make_fig*.py`; `robot_configs/` cuRobo YAMLs for the fleet, `mujoco_fk_ref_*.npz` FK reference checks |
| `benchmark/` | metrics (`metrics.py`: foot skate, jerk, self-collision, tracking error), evaluators for each experiment, Unitree G1 LAFAN1 retargeting CSVs (public HF `lvhaidong/LAFAN1_Retargeting_Dataset`, baseline B5) |
| `results/` | per-experiment JSON/MD/PNG/log outputs: `baseline_v0`, `pareto_v0`, `ablation_v1`, `fleet_v0`, `lafan_all10_v0`, `amass_v0`, `nullspace_floor`, `oracle_v0`, `physics_v0`, `wp2_v*`, `teaser_v0`. Raw trajectory pickles (103 MB) and mp4 rollouts are not committed; `EXCLUDED_FILES.txt` lists them. |
| `notes/` | experiment reports, adversarial/rigor self-reviews, related work, submission plan |
| `env/` | `conda env export` + `pip freeze` for the two envs used (`curobo`: optimiser, torch 2.11+cu128; `gmr`: MuJoCo 3.10 metrics), GPU/driver |

Inputs not in the repo: LAFAN1 BVH (`~/code/GMR/assets/lafan1/`), AMASS/ACCAD (`/data/dancefleet_datasets/amass`),
robot MJCF/URDF from each vendor. Scripts embed absolute paths to `~/code/GMR`, `~/code/GVHMR`,
`~/code/robot_retargeter`; the upstream pipeline they build on is documented in `../pipeline/`.

Typical run (curobo env):

```bash
conda activate curobo
python curobo/run_null_space_fleet.py       # 12 robots x 10 LAFAN1 sequences
python curobo/nullspace_floor_analysis.py   # ker(J) fraction + random floor
python curobo/kinodynamic_oracle_solve.py && python curobo/oracle_eval.py
conda activate gmr && python benchmark/eval_fleet.py
```
