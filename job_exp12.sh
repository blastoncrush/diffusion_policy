#!/bin/bash
# Experiment 12: detour candidates (detour.py, rapport.md section 7.3).
# Diagnosis of exp. 11: on the long barrier, 77 % of the failures never take the agent to the
# other side, and a larger search (16 candidates, 40 steps) changes nothing (+0 pt): the
# policy never PROPOSES going around, so choosing among its plans cannot help. Here up to 8
# geometric repositioning routes (around the obstacle and the block, to points around the
# block) join the candidates; the learned-model look-ahead judges them like the others, over
# the same horizon, ties keeping a policy plan.
#   lm8h2d_dt8    exp 11 lm8h2d   + --detour 8
#   lm16h4d_dt8   exp 11 lm16h4d  + --detour 8
# Barrier: the target. Disk and frame 320 px: checks that detours do not break what works
# (frame: detours stay inside, they cannot create the pushes from outside that it lacks).
# Same seeds / sample_seed as exp 11: paired with exp11/<C>_lm8h2d and exp11/<C>_lm16h4d.
# 18 tasks, cheapest first; ~1.5x the cost of the base config (up to 24 candidates instead
# of 16). Estimated ~8 h in all with 4 tasks at a time.
# Launch:  mkdir -p logs && sbatch job_exp12.sh
#SBATCH --job-name=guid_exp12
#SBATCH --array=0-17
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=15:00:00
#SBATCH --output=logs/guid_exp12_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
CONS_NAMES=(barrier disk frame160)
CONS_ARGS=("--constraint wall --wall 100,256,412,256,20"
           "--constraint disk"
           "--constraint frame --frame 96,96,416,416")
SEL="--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt --lookahead_dense 0.1 --detour 8"
CFG_NAMES=(lm8h2d_dt8 lm16h4d_dt8)
CFG_ARGS=("$SEL --lookahead_k 8 --lookahead_plans 2"
          "$SEL --lookahead_k 16 --lookahead_plans 4")

T=$SLURM_ARRAY_TASK_ID
V=$((T / 9)); C=$(((T % 9) / 3)); M=$((T % 3))
OUT=data/guidance_output/exp12/${CONS_NAMES[$C]}_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: ${CONS_NAMES[$C]} ${CFG_NAMES[$V]} model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} ${CONS_ARGS[$C]} -d cuda ${CFG_ARGS[$V]} \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
