#!/bin/bash
# Experiment 4 (rapport.md, section 8): ablations on the original seeds (4300000-4300099),
# model train_0, n_action_steps = 8. 10 tasks, 4 chunks of 25 episodes each.
# Launch:  mkdir -p logs && sbatch job_ablation.sh
# Analyse: python guidance_stats.py -r data/guidance_output    (ablation runs are paired
#          with the experiment-1 baseline disk@0, same seeds and checkpoint)
#SBATCH --job-name=guid_abl
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=8:00:00
#SBATCH --output=logs/guid_abl_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

#            name           constraint  args                                                         lambdas
TASKS=("dps              disk  --guidance_mode=dps                                                 3,10,30"
       "backward         disk  --guidance_mode=backward                                            0.3,1"
       "backward_pd      disk  --guidance_mode=backward --proj_target=pd                           0.3,1"
       "recurrence4      disk  --recurrence=4                                                      10"
       "pdproj           disk  --proj_target=pd --final_proj=10                                    0"
       "pd_pdproj        disk  --pd_aware --proj_target=pd --final_proj=10                         10,30,100"
       "dispersion       disk  --dispersion_k=8                                                    0"
       "sample_seed1     disk  --sample_seed=1                                                     0,30,100"
       "sample_seed2     disk  --sample_seed=2                                                     0,30,100"
       "wall_pd_pdproj   wall  --pd_aware --proj_target=pd --final_proj=10                         3,30")
read -r NAME C REST <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
LAMS=${REST##* }; ARGS=${REST% *}
OUT=data/guidance_output/ablation/${NAME}
mkdir -p $OUT
CKPT=data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
echo "task $SLURM_ARRAY_TASK_ID: $NAME $C ($ARGS) lambdas=$LAMS on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c $CKPT --constraint $C -d cuda $ARGS \
    -l $LAMS -n 25 --start_seed $((4300000 + 25*k)) \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
