#!/bin/bash
# Experiment 7 (rapport.md, section 10): propose-simulate-select. At every planning step, draw
# K = 8 plans with the PD projection (pdproj0), execute each one in a private copy of the
# simulator, let the method continue for M more plans, keep the plan whose look-ahead reaches
# the highest coverage without violation. The simulator is a privileged perfect model: this is
# an UPPER BOUND of what plan selection can bring, not a deployable method.
# Held-out seeds 4300100-4300199 x 3 models, written into confirm/ so that every run is paired
# with experiments 3 and 5 (disk_none, disk_pdproj0, wall_none, ...).
# 12 tasks = 4 configs x 3 models.
# Launch:  mkdir -p logs && sbatch job_exp7.sh
# Analyse: python guidance_stats.py -r data/guidance_output/confirm --pool_models
#SBATCH --job-name=guid_la
#SBATCH --array=0-11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/guid_la_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
PDPROJ="--proj_target pd --final_proj 10"
#          name            constraint  extra args
CFGS=("disk_la8h0        disk  --lookahead_k 8 --lookahead_plans 0"
      "disk_la8h2        disk  --lookahead_k 8 --lookahead_plans 2"
      "wall_pdproj0      wall  "
      "wall_la8h2        wall  --lookahead_k 8 --lookahead_plans 2")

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
