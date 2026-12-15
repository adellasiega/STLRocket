#!/bin/bash
# Test-set comparison of STLRocket, MultiRocket-Hydra, catch22, the STL decision tree of
# Bombara and Belta, ROCKET, QUANT, DrCIF, RDST, 1-NN DTW_D and TLINet on 30 resamples of every dataset, as SLURM arrays of
# scripts/run_comparison.sh: run r is trained and tested on resample r (0: the official
# split; r > 0: stratified resample with the same train size and class counts), seed r.
# Then:
#   python scripts/plot_comparison.py --res_dir results/comparison_resamples
#
# Separate arrays, so the slow methods do not hold back the others:
#   fast     stlrocket, multirockethydra, catch22 (the SBATCH settings of run_comparison.sh)
#   bombara  hours per run on the largest datasets; extra options with BOMBARA_SBATCH
#   aeon2    rocket, quant, rdst (aeon defaults; the SBATCH settings of run_comparison.sh)
#   drcif    DrCIF, 200 interval trees: hours on EigenWorms, PEMS-SF, DuckDuckGeese; 2-day limit, extra options
#            with DRCIF_SBATCH. Fails on PenDigits (aeon rejects near-constant length-3 intervals of
#            its derived series), so it is missing there
#   dtw      1-NN DTW_D, full window, O(N_tr N_te T^2 V): slowest on EigenWorms and MotorImagery;
#            2-day limit, 8 CPUs (QOS cap) and 64G (aeon keeps a T x T cost matrix per worker, ~2.6 GB on
#            EigenWorms); extra options with DTW_SBATCH
#   tlinet   TLINet (baselines.classification.tlinet): 3 architectures x CV folds + refit, 500 epochs each;
#            hours on the many-channel or long datasets; extra options with TLINET_SBATCH
# ROGE has its own submit script, with per-dataset resources: scripts/run_roge_comparison.sh
# Results are per (dataset, resample, method) and complete methods are skipped, so
# resubmitting redoes only the unfinished ones.
#
# Usage, from PROJECT_DIR (the environment variables of run_comparison.sh apply):
#   bash scripts/run_resample_comparison.sh                                   # every array
#   PART=fast bash scripts/run_resample_comparison.sh                         # one array: fast, bombara, aeon2, drcif, dtw or tlinet
#   ONLY=EigenWorms RUNS="0" PART=dtw bash scripts/run_resample_comparison.sh   # time the worst case first
#   DRY_RUN=1 bash scripts/run_resample_comparison.sh                         # print the commands
#   ONLY=BasicMotions RUNS="0 1" bash scripts/run_resample_comparison.sh      # smoke test
# The longest time limit of each partition: sinfo -o "%P %l"

PROJECT_DIR="/share/ai-lab/adsiega/STLRocket"
export OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/comparison_resamples}"
export RESAMPLE=1
export RUNS="${RUNS:-$(seq -s ' ' 0 29)}"
PART="${PART:-all}"
HERE="$(dirname "$0")"

case "$PART" in all|fast|bombara|aeon2|drcif|dtw|tlinet) ;; *) echo "PART must be all, fast, bombara, aeon2, drcif, dtw or tlinet" >&2; exit 1 ;; esac

if [[ "$PART" == "all" || "$PART" == "fast" ]]; then
    METHODS="stlrocket multirockethydra catch22" bash "$HERE/run_comparison.sh" || exit $?
fi
if [[ "$PART" == "all" || "$PART" == "bombara" ]]; then
    METHODS="bombara" SBATCH_EXTRA="--job-name=stl_bombara ${BOMBARA_SBATCH:-}" \
        bash "$HERE/run_comparison.sh" || exit $?
fi
if [[ "$PART" == "all" || "$PART" == "aeon2" ]]; then
    METHODS="rocket quant rdst" SBATCH_EXTRA="--job-name=stl_aeon2 ${AEON2_SBATCH:-}" \
        bash "$HERE/run_comparison.sh" || exit $?
fi
if [[ "$PART" == "all" || "$PART" == "drcif" ]]; then
    METHODS="drcif" SBATCH_EXTRA="--job-name=stl_drcif --time=2-00:00:00 ${DRCIF_SBATCH:-}" \
        bash "$HERE/run_comparison.sh" || exit $?
fi
if [[ "$PART" == "all" || "$PART" == "dtw" ]]; then
    METHODS="dtw_d" SBATCH_EXTRA="--job-name=stl_dtw --time=2-00:00:00 --cpus-per-task=8 --mem=64G ${DTW_SBATCH:-}" \
        bash "$HERE/run_comparison.sh" || exit $?
fi
if [[ "$PART" == "all" || "$PART" == "tlinet" ]]; then
    METHODS="tlinet" SBATCH_EXTRA="--job-name=stl_tlinet ${TLINET_SBATCH:-}" \
        bash "$HERE/run_comparison.sh" || exit $?
fi
