#!/bin/bash
# Experiment 14: detect the conflict between the policy and the constraint, resolve it only
# there (rapport.md, section 6).
# Diagnosis (exp. 11, hesitation.py): failures spend 16-25 % of their steps hesitating near
# the zone (agent travels, goes nowhere, block still), successes 2 %; in 93-98 % of these
# failures the unconstrained policy goes through the zone, and on the disk the hesitation
# starts at the very step it would enter (66 vs 65).
# Detector (free): CONFLICT = the projection had to move the median raw plan by > 5 px;
# TRIGGER = conflict at two decisions in a row, or conflict + hesitation. Only then:
#   lm16h4d_hz     look-ahead 72 steps instead of 40 (--resolve_horizon 8)
#   lm16h4d_int    imagine the UNCONSTRAINED policy (3 plans, learned block model), aim
#                  detours at where it comes out of the zone, follow a chosen detour to its
#                  end (--resolve_intent --commit)
#   lm16h4d_both   both
# Base = exp 11 lm16h4d (16 candidates, 40 steps, dense term), same seeds: paired with
# exp11/<C>_lm16h4d. Disk: checks that nothing breaks where the policy copes.
# 27 tasks; ~1.5-1.8x the base cost when triggers fire: ~12 h with 4 tasks at a time.
# Launch:  mkdir -p logs && sbatch job_exp14.sh
#SBATCH --job-name=guid_exp14
#SBATCH --array=0-26
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=15:00:00
#SBATCH --output=logs/guid_exp14_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
CONS_NAMES=(barrier frame160 disk)
CONS_ARGS=("--constraint wall --wall 100,256,412,256,20"
           "--constraint frame --frame 96,96,416,416"
           "--constraint disk")
SEL="--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt --lookahead_dense 0.1 --lookahead_k 16 --lookahead_plans 4"
CFG_NAMES=(lm16h4d_int lm16h4d_hz lm16h4d_both)
CFG_ARGS=("$SEL --resolve_intent --commit"
          "$SEL --resolve_horizon 8"
          "$SEL --resolve_horizon 8 --resolve_intent --commit")

T=$SLURM_ARRAY_TASK_ID
V=$((T / 9)); C=$(((T % 9) / 3)); M=$((T % 3))
OUT=data/guidance_output/exp14/${CONS_NAMES[$C]}_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: ${CONS_NAMES[$C]} ${CFG_NAMES[$V]} model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} ${CONS_ARGS[$C]} -d cuda ${CFG_ARGS[$V]} \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
