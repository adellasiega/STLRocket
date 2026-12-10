#!/bin/bash
#SBATCH --job-name=stl_clf_ablation
#SBATCH --output=logs/slurm/clf_ablation_%A_%a.out
#SBATCH --error=logs/slurm/clf_ablation_%A_%a.err
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=32G --time=2-00:00:00
#SBATCH --partition=Main

# Classifier ablation: lasso vs ridge vs decision tree on the same STL bank
# (scripts/run_ridge_corr.py --corr_thresholds none) as a SLURM array. Validation only.
#
# Usage, from PROJECT_DIR, with DEPTH and N_FORMULAS the best depth d* and number of formulae M*
# of the depth x M ablation (scripts/run_ablation.sh, stage 1):
#   DEPTH=2 N_FORMULAS=10000 bash scripts/run_classifier_ablation.sh
#   DEPTH=2 N_FORMULAS=10000 DRY_RUN=1 bash scripts/run_classifier_ablation.sh   # print, submit nothing
#
# Each array task runs one dataset for RUNS_PER_TASK consecutive runs; the bank is built once per
# run and the three classifiers are fitted on it. seed = BASE_SEED + run, so splits and formulae
# are those of the same run in scripts/run_ablation.sh.

# ============================== configuration ==============================
PROJECT_DIR="/share/ai-lab/adsiega/STLRocket"
VENV="/share/ai-lab/adsiega/STLRocket/env"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/ablation/classifier}"

# The 10 datasets shared by the classifier ablations (see scripts/run_ablation.sh):
# np.random.default_rng(0).choice(pool, 10, replace=False), pool = the 26 UEA datasets sorted
# case-insensitively, minus the three at chance (AtrialFibrillation, StandWalkJump,
# SelfRegulationSCP2) and Handwriting (too few series per class for the fit/val split).
DATASETS=(
    ArticularyWordRecognition BasicMotions DuckDuckGeese EigenWorms Epilepsy
    EthanolConcentration FaceDetection Heartbeat PenDigits RacketSports
)
N_RUNS=10
RUNS_PER_TASK=2

# Fixed: the best configuration of stage 1 (required), no Until, the lasso settings of run_ablation.sh
DEPTH="${DEPTH:?set DEPTH to the best depth of the depth x M ablation}"
N_FORMULAS="${N_FORMULAS:?set N_FORMULAS to the best M of the depth x M ablation}"
CLASSIFIERS=(lasso ridge tree)
FIT_INTERCEPT=false
VAL_RATIO=0.25
CV=3
CUT_POINT=1.0
BASE_SEED=0
# ===========================================================================

N_D=${#DATASETS[@]}
N_GROUPS=$(( (N_RUNS + RUNS_PER_TASK - 1) / RUNS_PER_TASK ))
N_TASKS=$(( N_D * N_GROUPS ))

task_command() {  # $1 = task id -> prints the python command
    local id=$1
    local dataset=${DATASETS[$(( id % N_D ))]}
    local group=$(( id / N_D ))
    local first=$(( group * RUNS_PER_TASK ))
    local last=$(( first + RUNS_PER_TASK - 1 < N_RUNS - 1 ? first + RUNS_PER_TASK - 1 : N_RUNS - 1 ))
    echo python -u scripts/run_ridge_corr.py \
        --datasets "$dataset" --runs $(seq "$first" "$last") --depth "$DEPTH" --n_formulas "$N_FORMULAS" \
        --corr_thresholds none --classifiers "${CLASSIFIERS[@]}" --fit_intercept "$FIT_INTERCEPT" \
        --val_ratio "$VAL_RATIO" --cv "$CV" --cut_point "$CUT_POINT" \
        --base_seed "$BASE_SEED" --device cpu \
        --output "${OUT_DIR}/${dataset}_d${DEPTH}_M${N_FORMULAS}_r${first}-${last}.csv"
}

# ---- not inside SLURM: submit (or print) the array ----
if [[ -z "$SLURM_ARRAY_TASK_ID" ]]; then
    if [[ -n "$DRY_RUN" ]]; then
        for (( i = 0; i < N_TASKS; i++ )); do echo "$i: $(task_command $i)"; done
        exit 0
    fi
    mkdir -p logs/slurm "$OUT_DIR"
    # DEPTH and N_FORMULAS reach the tasks through the environment (sbatch exports it)
    sbatch --array=0-$(( N_TASKS - 1 )) "$0"
    exit $?
fi

# ---- inside an array task ----
read -r -a CMD <<< "$(task_command "$SLURM_ARRAY_TASK_ID")"
OUT=${CMD[-1]}

# BLAS/OpenMP and torch otherwise size their pools from the physical node core
# count, not this job's allocation, oversubscribing when tasks share a node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

source "${VENV}/bin/activate"
cd "$PROJECT_DIR" || exit 1
rm -f "$OUT"  # run_ridge_corr.py appends: a resubmitted task must not duplicate rows

echo "Task ${SLURM_ARRAY_TASK_ID}: ${CMD[*]}"
"${CMD[@]}"
