#!/bin/bash
# Experiment 10 (rapport.md, section 7): two harder constraints, policy alone vs deployable
# selection (learned block model, which also projects every candidate onto the constraint).
#   frame110  the agent must stay in a 220 px square centred on the goal (tighter than exp. 9)
#   barrier   a long virtual barrier across the middle of the screen, y = 256, x = 100..412,
#             20 px thick; it cuts the goal T, so finishing needs pushes from both sides and
#             long detours around its ends (about 90 px gaps at each end)
# Held-out seeds 4300100-4300199 x 3 models. 12 tasks = 2 constraints x 2 configs x 3 models.
# Needs data/block_model.pt.
# Launch:  mkdir -p logs && sbatch job_exp10.sh
# Analyse: python guidance_stats.py -r data/guidance_output/exp10 --pool_models
#SBATCH --job-name=guid_exp10
#SBATCH --array=0-11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/guid_exp10_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
CONS_NAMES=(frame110 barrier)
CONS_ARGS=("--constraint frame --frame 146,146,366,366"
           "--constraint wall --wall 100,256,412,256,20")
CFG_NAMES=(none lm8h2)
CFG_ARGS=(""
          "--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt --lookahead_k 8 --lookahead_plans 2")

T=$SLURM_ARRAY_TASK_ID
C=$((T / 6)); V=$(((T % 6) / 3)); M=$((T % 3))
OUT=data/guidance_output/exp10/${CONS_NAMES[$C]}_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: ${CONS_NAMES[$C]} ${CFG_NAMES[$V]} model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} ${CONS_ARGS[$C]} -d cuda ${CFG_ARGS[$V]} \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
