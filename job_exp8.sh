#!/bin/bash
# Experiment 8 (rapport.md, section 12): DEPLOYABLE propose-simulate-select. Same selection as
# experiment 7, but the look-ahead never touches the simulator: the agent follows the exact PD
# law (kinematic body) and the block moves by a model learned on the demonstrations only
# (block_model.py, file data/block_model.pt, copied from the Mac before launching).
# Held-out seeds 4300100-4300199 x 3 models, written into confirm/ to be paired with the
# oracle look-ahead of experiment 7 (disk_la8h2, wall_la8h2, disk_la8h0) and with pdproj0.
# Control disk_freela8h2: ORACLE look-ahead without constraint (disk moved off the board), to
# measure the cost of the constraint at equal selection (its violation of the real disk is
# recomputed from agent_traj at analysis time).
# 12 tasks = 4 configs x 3 models.
# Launch:  mkdir -p logs && sbatch job_exp8.sh
# Analyse: python guidance_stats.py -r data/guidance_output/confirm --pool_models
#SBATCH --job-name=guid_lm
#SBATCH --array=0-11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/guid_lm_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
PDPROJ="--proj_target pd --final_proj 10"
LM="--lookahead_model data/block_model.pt"
#          name            constraint  extra args
CFGS=("disk_lm8h2        disk  $LM --lookahead_k 8 --lookahead_plans 2"
      "wall_lm8h2        wall  $LM --lookahead_k 8 --lookahead_plans 2"
      "disk_lm8h0        disk  $LM --lookahead_k 8 --lookahead_plans 0"
      "disk_freela8h2    disk  --zone 1000,1000,1 --lookahead_k 8 --lookahead_plans 2")

T=$SLURM_ARRAY_TASK_ID
M=$((T % 3)); V=$((T / 3))
read -r NAME C EXTRA <<< "${CFGS[$V]}"
OUT=data/guidance_output/confirm/${NAME}_m${M}
mkdir -p $OUT
echo "task $T: $NAME ($C, $PDPROJ $EXTRA) model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} --constraint $C -d cuda $PDPROJ $EXTRA \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
