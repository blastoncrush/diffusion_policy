#!/bin/bash
# Experiment 13: new obstacles made of several parts, and detours kept only when clearly
# better (rapport.md, section 4).
#   pillars      4 small forbidden disks (r = 30) around the goal: clutter, narrow passages
#   ushape       a U of 3 walls around the goal, open at the top: a cul-de-sac, the agent
#                must enter through the opening
#   barrier_low  a long barrier y = 380, x = 60..452 that does NOT cut the goal: blocks
#                starting below must be pushed across it, the agent going around its ends
# Configs: none (policy alone), lm16h4d (exp 11 best selection), lm16h4d_dt8g (+ 8 detour
# candidates, a detour must beat the best policy plan by 0.1 in score).
# Gating check: disk and barrier with lm16h4d_dt8g, paired with exp 12 lm16h4d_dt8 (on the
# disk ungated detours cost -0.08). Note: detour.py now routes by shortest path in a
# visibility graph (needed for the U), instead of at most two via points.
# 33 tasks = 11 (constraint, config) pairs x 3 models, fast ones first. ~8 h with 4 at a time.
# Launch:  mkdir -p logs && sbatch job_exp13.sh
#SBATCH --job-name=guid_exp13
#SBATCH --array=0-32
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=15:00:00
#SBATCH --output=logs/guid_exp13_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
cons_args() {
  case $1 in
    pillars)     echo "--constraint multi --parts disk:156,156,30;disk:356,156,30;disk:156,356,30;disk:356,356,30" ;;
    ushape)      echo "--constraint multi --parts wall:110,110,110,402,20;wall:110,402,402,402,20;wall:402,402,402,110,20" ;;
    barrier_low) echo "--constraint multi --parts wall:60,380,452,380,20" ;;
    disk)        echo "--constraint disk" ;;
    barrier)     echo "--constraint wall --wall 100,256,412,256,20" ;;
  esac
}
SEL="--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt --lookahead_dense 0.1 --lookahead_k 16 --lookahead_plans 4"
cfg_args() {
  case $1 in
    none)         echo "" ;;
    lm16h4d)      echo "$SEL" ;;
    lm16h4d_dt8g) echo "$SEL --detour 8 --detour_margin 0.1" ;;
  esac
}
PAIRS=(pillars:none ushape:none barrier_low:none
       pillars:lm16h4d ushape:lm16h4d barrier_low:lm16h4d
       pillars:lm16h4d_dt8g ushape:lm16h4d_dt8g barrier_low:lm16h4d_dt8g
       disk:lm16h4d_dt8g barrier:lm16h4d_dt8g)

T=$SLURM_ARRAY_TASK_ID
P=${PAIRS[$((T / 3))]}; M=$((T % 3))
C=${P%%:*}; V=${P##*:}
OUT=data/guidance_output/exp13/${C}_${V}_m${M}
mkdir -p $OUT
echo "task $T: $C $V model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} $(cons_args $C) -d cuda $(cfg_args $V) \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
