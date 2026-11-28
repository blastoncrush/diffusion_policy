#!/bin/bash
# Experiment 2: are the residual violations caused by PD tracking? (see rapport.md, section 6)
# 10 tasks: disk x {none, proj, pd} x n_action_steps {8,4,2}  +  wall pd (Ta=8, control)
# Launch:  mkdir -p logs && sbatch job_replan.sh      Then:  python guidance_replan.py
#SBATCH --job-name=guid_replan
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=6:00:00
#SBATCH --output=logs/guid_replan_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

CFG_NAMES=(none           proj             pd)
CFG_ARGS=(""              "--final_proj 5" "--pd_aware --final_proj 5")
CFG_LAMS=(0               0,3,30           3,10,30)
TAS=(8 4 2)

T=$SLURM_ARRAY_TASK_ID
if [ $T -lt 9 ]; then
  C=disk; V=$((T % 3)); TA=${TAS[$((T / 3))]}
else
  C=wall; V=2; TA=8
fi
OUT=data/guidance_output/replan/${C}_${CFG_NAMES[$V]}_ta${TA}
mkdir -p $OUT
CKPT=data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
echo "task $T: $C ${CFG_NAMES[$V]} (${CFG_ARGS[$V]}) Ta=$TA lambdas=${CFG_LAMS[$V]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c $CKPT --constraint $C -d cuda ${CFG_ARGS[$V]} \
    --n_action_steps $TA -l ${CFG_LAMS[$V]} -n 25 --start_seed $((4300000 + 25*k)) \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
