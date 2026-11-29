#!/bin/bash
# Experiment 9 (rapport.md, section 6): a FRAME the agent must not leave (keep-in constraint).
# The frame becomes active once the agent has entered it (Push-T resets the agent anywhere in
# [50,450]^2), so no episode is excluded. Three sizes centred on the goal (half-width 190, 160,
# 130 px), three methods: unconstrained policy, PD projection (pdproj0), deployable selection
# with the learned block model (lm8h2). Held-out seeds 4300100-4300199 x 3 models.
# 27 tasks = 3 frames x 3 configs x 3 models. Needs data/block_model.pt (copied for exp. 8).
# Launch:  mkdir -p logs && sbatch job_exp9.sh
# Analyse: python guidance_stats.py -r data/guidance_output/frame --pool_models
#SBATCH --job-name=guid_frame
#SBATCH --array=0-26
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/guid_frame_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
HALF=(190 160 130)
CFG_NAMES=(none pdproj0 lm8h2)
CFG_ARGS=(""
          "--proj_target pd --final_proj 10"
          "--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt --lookahead_k 8 --lookahead_plans 2")

T=$SLURM_ARRAY_TASK_ID
H=${HALF[$((T / 9))]}; V=$(((T % 9) / 3)); M=$((T % 3))
FRAME="$((256 - H)),$((256 - H)),$((256 + H)),$((256 + H))"
OUT=data/guidance_output/frame/frame${H}_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: frame $FRAME, ${CFG_NAMES[$V]}, model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} --constraint frame --frame $FRAME -d cuda ${CFG_ARGS[$V]} \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
