#!/bin/bash
# Experiment 3 (rapport.md, section 7): confirmation on NEW env seeds (4300100-4300199,
# never used to choose a configuration) x 3 model seeds (train_0/1/2 published checkpoints).
# 36 tasks = 2 constraints x 6 configs x 3 models, one lambda each, 4 chunks of 25 episodes.
# Launch:  mkdir -p logs && sbatch job_confirm.sh
# Analyse: python guidance_stats.py -r data/guidance_output/confirm --pool_models
#SBATCH --job-name=guid_confirm
#SBATCH --array=0-35
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=logs/guid_confirm_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
CONSTRAINTS=(disk wall)
# configurations chosen on seeds 4300000-4300099 (experiments 1, 1bis, 2)
CFG_NAMES=(none  guid10  proj3             m25proj30                       pd30                        pdpd30)
CFG_ARGS=(""     ""      "--final_proj 5"  "--margin 25 --final_proj 5"   "--pd_aware --final_proj 5" "--pd_aware --proj_target pd --final_proj 10")
CFG_LAMS=(0      10      3                 30                              30                          30)

T=$SLURM_ARRAY_TASK_ID
M=$((T % 3)); V=$(((T / 3) % 6)); C=${CONSTRAINTS[$((T / 18))]}
OUT=data/guidance_output/confirm/${C}_${CFG_NAMES[$V]}_m${M}
mkdir -p $OUT
echo "task $T: $C ${CFG_NAMES[$V]} (${CFG_ARGS[$V]}) lambda=${CFG_LAMS[$V]} model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} --constraint $C -d cuda ${CFG_ARGS[$V]} \
    -l ${CFG_LAMS[$V]} -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
