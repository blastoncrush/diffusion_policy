#!/bin/bash
# Job array: 2 constraints x 4 variants = 8 tasks, each = 4 chunks of 25 seeds in parallel.
# Launch:  sbatch job_variants.sh      Then:  python guidance_compare.py --constraint disk|wall
#SBATCH --job-name=guid_var
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/guid_var_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

CONSTRAINTS=(disk wall)
# name | extra args | lambdas   (the plain-guidance baseline already exists in disk/ and wall/)
NAMES=(m25            proj            m25_proj                        bok16)
ARGS=("--margin 25"   "--final_proj 5" "--margin 25 --final_proj 5"   "--best_of_k 16")
LAMS=(3,10,30,100     0,3,10,30,100    3,10,30                        0,3,10)

C=${CONSTRAINTS[$((SLURM_ARRAY_TASK_ID / 4))]}
V=$((SLURM_ARRAY_TASK_ID % 4))
OUT=data/guidance_output/${C}_${NAMES[$V]}
mkdir -p $OUT
CKPT=data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
echo "task $SLURM_ARRAY_TASK_ID: $C ${NAMES[$V]} (${ARGS[$V]}) lambdas=${LAMS[$V]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c $CKPT --constraint $C -d cuda ${ARGS[$V]} \
    -l ${LAMS[$V]} -n 25 --start_seed $((4300000 + 25*k)) \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
