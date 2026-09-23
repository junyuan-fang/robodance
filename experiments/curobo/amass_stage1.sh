#!/usr/bin/env bash
# AMASS generalization stage 1: ACCAD SMPL-X npz -> G1 pkl -> prep(ground+face)
# -> ccrp source CSV, for every sequence in amass_seqs.txt. Mirrors GMR's
# scripts/lafan_bench_stage1.sh but entering via SMPL-X npz (AMASS) instead of
# bvh (LAFAN). All in the gmr env. Idempotent-ish (overwrites outputs).
set -uo pipefail
GMR=/home/xinmiao/code/GMR
RR=/home/xinmiao/code/robot_retargeter
DF=/home/xinmiao/code/dancefleet
GMRPY=/home/xinmiao/.conda/envs/gmr/bin/python
AMASS=/data/dancefleet_datasets/amass/ACCAD
SEQS="$DF/curobo/amass_seqs.txt"
LOG=$GMR/outputs/amass_logs
mkdir -p "$LOG" "$RR/dataset/web_dance"
cd "$GMR"

echo "===== [1] AMASS npz -> G1 pkl (30fps) $(date +%H:%M:%S) ====="
while IFS=$'\t' read -r slug rel cat; do
  [[ -z "$slug" ]] && continue
  npz="$AMASS/$rel"
  out="outputs/g1_amass_${slug}.pkl"
  echo "--- $slug <- $rel"
  MUJOCO_GL=egl "$GMRPY" "$DF/curobo/amass_smplx_to_g1.py" \
    --smplx_file "$npz" --save_path "$out" \
    > "$LOG/convert_${slug}.log" 2>&1 \
    || { echo "CONVERT FAIL $slug (see $LOG/convert_${slug}.log)"; }
done < "$SEQS"

echo "===== [2] prep --no_trim (ground+face) $(date +%H:%M:%S) ====="
while IFS=$'\t' read -r slug rel cat; do
  [[ -z "$slug" ]] && continue
  in="outputs/g1_amass_${slug}.pkl"; outp="outputs/g1_amass_${slug}_stage.pkl"
  [[ -f "$in" ]] || { echo "MISSING $in, skip prep"; continue; }
  MUJOCO_GL=egl "$GMRPY" scripts/prep_web_dance.py --in "$in" --out "$outp" --no_trim \
    > "$LOG/prep_${slug}.log" 2>&1 || { echo "PREP FAIL $slug"; }
done < "$SEQS"

echo "===== [3] g1 stage pkl -> ccrp CSV $(date +%H:%M:%S) ====="
while IFS=$'\t' read -r slug rel cat; do
  [[ -z "$slug" ]] && continue
  stage="outputs/g1_amass_${slug}_stage.pkl"
  csv="$RR/dataset/web_dance/amass_${slug}_g1.csv"
  [[ -f "$stage" ]] || { echo "MISSING $stage, skip csv"; continue; }
  "$GMRPY" scripts/g1_pkl_to_csv.py --pkl "$stage" --csv "$csv" \
    > "$LOG/csv_${slug}.log" 2>&1 || { echo "CSV FAIL $slug"; }
done < "$SEQS"

echo "===== stage1 DONE $(date +%H:%M:%S) ====="
echo "--- g1 stage pkls ---"; ls outputs/g1_amass_*_stage.pkl 2>/dev/null | wc -l
echo "--- csvs ---"; ls "$RR"/dataset/web_dance/amass_*_g1.csv 2>/dev/null | wc -l
