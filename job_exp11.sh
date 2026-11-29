#!/bin/bash
# Experiment 11: a better look-ahead selection (learned block model, deployable).
# Today the candidates are ranked only by the best coverage they reach in 24 steps: when the
# block is far from the goal every candidate scores ~0 and the first one wins (ties), and
# 24 steps are too short to see a detour around a barrier or along a frame edge pay off.
#   lm8h2d   same budget as lm8h2 (K=8, 2 further plans) + dense progress term
#            (--lookahead_dense 0.1: -0.1 per 100 px of block-to-goal keypoint distance)
#   lm16h4   K=16 candidates, 4 further plans (40-step look-ahead), coverage only
#   lm16h4d  both
# Constraints where selection still loses most: disk (0.60 vs 0.90 free), frame160 (0.32),
# barrier (0.17). Same held-out seeds 4300100-4300199 and sample_seed as exp 8/9/10, so the
# runs pair with confirm/disk_lm8h2, frame/frame160_lm8h2, exp10/barrier_lm8h2.
# 27 tasks = 3 configs x 3 constraints x 3 models, cheapest config first. QOS: 4 at a time,
# estimated ~10 h in all (lm16h4* ~3.3x the cost of lm8h2, i.e. ~2 h per task).
# Needs data/block_model.pt.
# Launch:  mkdir -p logs && sbatch job_exp11.sh
#SBATCH --job-name=guid_exp11
#SBATCH --array=0-26
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=15:00:00
#SBATCH --output=logs/guid_exp11_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
CONS_NAMES=(disk frame160 barrier)
CONS_ARGS=("--constraint disk"
           "--constraint frame --frame 96,96,416,416"
           "--constraint wall --wall 100,256,412,256,20")
SEL="--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt"
CFG_NAMES=(lm8h2d lm16h4 lm16h4d)
CFG_ARGS=("$SEL --lookahead_k 8 --lookahead_plans 2 --lookahead_dense 0.1"
          "$SEL --lookahead_k 16 --lookahead_plans 4"
          "$SEL --lookahead_k 16 --lookahead_plans 4 --lookahead_dense 0.1")

T=$SLURM_ARRAY_TASK_ID
V=$((T / 9)); C=$(((T % 9) / 3)); M=$((T % 3))
OUT=data/guidance_output/exp11/${CONS_NAMES[$C]}_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: ${CONS_NAMES[$C]} ${CFG_NAMES[$V]} model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} ${CONS_ARGS[$C]} -d cuda ${CFG_ARGS[$V]} \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
