#!/bin/bash
# Experiment 6 (rapport.md, section 10): does the residual success loss come from the method or
# from WHERE the disk is? The report's disk (200,400) touches the goal T (1.9 px gap). Move the
# disk (radius 50) to 7 positions at increasing distance from the goal T and run, on each,
# the unconstrained policy and the PD projection (pdproj0). Model train_0, held-out seeds
# 4300100-4300199, sampler seed 0. 14 tasks = 7 positions x 2 configs.
# Launch:  mkdir -p logs && sbatch job_exp6.sh
# Analyse: python guidance_geometry.py -r data/guidance_output/geometry
#SBATCH --job-name=guid_geom
#SBATCH --array=0-13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=logs/guid_geom_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# disk centres; gap between the disk edge and the goal T in px: 2, 35, 42, 58, 80, 97, 141
POS=("200,400" "110,260" "330,200" "256,430" "380,400" "110,110" "400,130")
CFG_NAMES=(none pdproj0)
CFG_ARGS=("" "--proj_target pd --final_proj 10")

T=$SLURM_ARRAY_TASK_ID
P=${POS[$((T / 2))]}; V=$((T % 2))
OUT=data/guidance_output/geometry/p${P/,/_}_${CFG_NAMES[$V]}
mkdir -p $OUT
CKPT=data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
echo "task $T: disk at $P, ${CFG_NAMES[$V]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c $CKPT --constraint disk --zone $P,50 -d cuda ${CFG_ARGS[$V]} \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed 0 \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
