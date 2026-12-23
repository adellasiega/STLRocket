#!/bin/bash
# Rerun of the aeon baselines of the resample comparison (MultiRocket-Hydra, catch22, ROCKET,
# QUANT, RDST) with balanced class weights, as one SLURM array of scripts/run_comparison.sh:
# 11 datasets x 30 resamples = 330 tasks, each running the 5 methods (1650 fits).
# Only the datasets whose train classes differ in size: on the other 15 every balanced weight
# is 1, so the unweighted results of results/comparison_resamples hold.
#
# Results go to a new folder, because run_comparison.py skips methods whose json exists.
#
# Usage, from PROJECT_DIR (the environment variables of run_comparison.sh apply):
#   DRY_RUN=1 bash scripts/run_weighted_baselines.sh                       # print the commands
#   ONLY=RacketSports RUNS="0" bash scripts/run_weighted_baselines.sh      # smoke test
#   bash scripts/run_weighted_baselines.sh                                 # the whole array
#
# When the array has drained, merge into a third folder, leaving both sources untouched (the
# weighted jsons replace the unweighted ones), and give it to the scripts as --res_dir:
#   M=results/comparison_resamples_merged; mkdir -p $M
#   for d in comparison_resamples comparison_resamples_weighted; do
#       rsync -a --include='*/' --include='*.json' --exclude='*' results/$d/ $M/
#   done

PROJECT_DIR="/share/ai-lab/adsiega/STLRocket"
export OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/comparison_resamples_weighted}"
export RESAMPLE=1
export RUNS="${RUNS:-$(seq -s ' ' 0 29)}"
export ONLY="${ONLY:-EigenWorms Epilepsy EthanolConcentration FingerMovements Handwriting Heartbeat LSST PEMS-SF PenDigits RacketSports SelfRegulationSCP1}"
export EXTRA_ARGS="--aeon_class_weight balanced ${EXTRA_ARGS:-}"

METHODS="multirockethydra catch22 rocket quant rdst" \
    SBATCH_EXTRA="--job-name=stl_weighted ${SBATCH_EXTRA:-}" \
    bash "$(dirname "$0")/run_comparison.sh"
