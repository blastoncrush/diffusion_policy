#!/bin/bash
# Experiment 5 (rapport.md, section 9): confirm the ablation winners on the held-out env seeds
# (4300100-4300199) x 3 model seeds, disk only. Same seeds/models/sample seeds as experiment 3,
# written into data/guidance_output/confirm/ so that every run is paired with disk_none_m<i>
# and disk_pdpd30_m<i> of experiment 3.
# 12 tasks = 4 configs x 3 models, one lambda each, 4 chunks of 25 episodes.
# Launch:  mkdir -p logs && sbatch job_exp5.sh
# Analyse: python guidance_stats.py -r data/guidance_output/confirm --pool_models
#SBATCH --job-name=guid_exp5
#SBATCH --array=0-11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/guid_exp5_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
# pdproj0   : PD-trajectory projection alone, no guidance        (is the guidance needed?)
# bwpd1     : backward guidance onto the PD-feasible set, lambda=1 (nothing to tune)
# dps30     : DPS guidance on the waypoints                        (exp. 4: keeps the success)
# dpspdpd30 : DPS + PD-aware cost + PD projection                  (best of both?)
CFG_NAMES=(pdproj0                          bwpd1                                                      dps30                   dpspdpd30)
CFG_ARGS=("--proj_target pd --final_proj 10" "--guidance_mode backward --proj_target pd --final_proj 10" "--guidance_mode dps"   "--guidance_mode dps --pd_aware --proj_target pd --final_proj 10")
CFG_LAMS=(0                                  1                                                          30                      30)

T=$SLURM_ARRAY_TASK_ID
M=$((T % 3)); V=$((T / 3))
OUT=data/guidance_output/confirm/disk_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: disk ${CFG_NAMES[$V]} (${CFG_ARGS[$V]}) lambda=${CFG_LAMS[$V]} model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} --constraint disk -d cuda ${CFG_ARGS[$V]} \
    -l ${CFG_LAMS[$V]} -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
