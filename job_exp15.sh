#!/bin/bash
# Experiment 15: final method on every constraint, and one last variant (rapport.md, section 6).
# Final method (exp. 13) = lm16h4d_dt8g: 16 candidates, 40-step look-ahead with the learned
# block model, + 8 geometric detours kept only if they beat the best policy plan by 0.1.
#   part A (12 tasks): lm16h4d_dt8g on the wall and the 3 frames, where it was never run, so
#     that the final table uses ONE method everywhere (paired with confirm/ and frame/).
#   part B (15 tasks): lm16h4d_dt8g_int = the same + exp. 14 conflict detector: when the
#     policy keeps wanting to cross the zone, detours aim at where the imagined unconstrained
#     policy would come out of it, and a chosen detour is followed to its end. Exp. 14 showed
#     +0.18 on the barrier but -0.07 on the disk WITHOUT the 0.1 filter; with it, does the
#     barrier gain stay and the disk loss vanish? Paired with exp13/<C>_lm16h4d_dt8g.
# 27 tasks, ~10 h with 4 at a time.
# Launch:  mkdir -p logs && sbatch job_exp15.sh
#SBATCH --job-name=guid_exp15
#SBATCH --array=0-26
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=15:00:00
#SBATCH --output=logs/guid_exp15_%A_%a.log
cd ~/diffusion_policy
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate ~/diffusion_policy/conda_envs/robodiff
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f data/block_model.pt || { echo "missing data/block_model.pt (scp it from the Mac)"; exit 1; }

CKPTS=(data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
       data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt
       data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt)
cons_args() {
  case $1 in
    wall)        echo "--constraint wall" ;;
    frame190)    echo "--constraint frame --frame 66,66,446,446" ;;
    frame160)    echo "--constraint frame --frame 96,96,416,416" ;;
    frame130)    echo "--constraint frame --frame 126,126,386,386" ;;
    disk)        echo "--constraint disk" ;;
    barrier)     echo "--constraint wall --wall 100,256,412,256,20" ;;
    pillars)     echo "--constraint multi --parts disk:156,156,30;disk:356,156,30;disk:156,356,30;disk:356,356,30" ;;
    ushape)      echo "--constraint multi --parts wall:110,110,110,402,20;wall:110,402,402,402,20;wall:402,402,402,110,20" ;;
    barrier_low) echo "--constraint multi --parts wall:60,380,452,380,20" ;;
  esac
}
SEL="--proj_target pd --final_proj 10 --lookahead_model data/block_model.pt --lookahead_dense 0.1 --lookahead_k 16 --lookahead_plans 4 --detour 8 --detour_margin 0.1"
cfg_args() {
  case $1 in
    lm16h4d_dt8g)     echo "$SEL" ;;
    lm16h4d_dt8g_int) echo "$SEL --resolve_intent --commit" ;;
  esac
}
PAIRS=(wall:lm16h4d_dt8g frame190:lm16h4d_dt8g frame160:lm16h4d_dt8g frame130:lm16h4d_dt8g
       disk:lm16h4d_dt8g_int barrier:lm16h4d_dt8g_int barrier_low:lm16h4d_dt8g_int
       pillars:lm16h4d_dt8g_int ushape:lm16h4d_dt8g_int)

T=$SLURM_ARRAY_TASK_ID
P=${PAIRS[$((T / 3))]}; M=$((T % 3))
C=${P%%:*}; V=${P##*:}
OUT=data/guidance_output/exp15/${C}_${V}_m${M}
mkdir -p $OUT
echo "task $T: $C $V model=${CKPTS[$M]} on $(hostname)"

for k in 0 1 2 3; do
  python guidance_experiment.py -c ${CKPTS[$M]} $(cons_args $C) -d cuda $(cfg_args $V) \
    -l 0 -n 25 --start_seed $((4300100 + 25*k)) --sample_seed $M \
    -o $OUT/chunk_$k > $OUT/chunk_$k.log 2>&1 &
done
wait
grep -h lambda= $OUT/chunk_*.log
