#!/bin/bash
#SBATCH --job-name=stl_instcmp
#SBATCH --output=logs/slurm/instcmp_%A_%a.out
#SBATCH --error=logs/slurm/instcmp_%A_%a.err
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=48G --time=2-00:00:00   # 32G: Anchors was OOM-killed on ~1 run in 10
#SBATCH --partition=Main

# STLRocket instance explanations against AXp, inflated AXp, probabilistic inflated AXp, LORE,
# LUX and Anchors (scripts/run_instance_comparison.py), with no cap on the rule length, as a
# SLURM array. The local-explanation experiment is two arrays on the same models and the same
# MAX_EXPLAINED test series per run (every method explains all of them):
#   bash scripts/run_instance_comparison.sh            # fixed: ours, AXp, IAXp, LORE -> results/local_v3/fixed
#   PR_SWEEP=1 bash scripts/run_instance_comparison.sh # sweep: ours over alpha, PIAXp over delta,
#                                                      # Anchors over tau, LUX over depth -> results/local_v3/sweep
# (scripts/analyze_local_comparison.py reads both). Needs in the venv: pip install --no-deps anchor-exp lime lux-explainer &&
# pip install lore-sa imbalanced-learn gower-multiprocessing numdifftools shap
#
# Usage, from PROJECT_DIR:
#   bash scripts/run_instance_comparison.sh              # fixed array, every dataset and run
#   DRY_RUN=1 bash scripts/run_instance_comparison.sh    # print every task's command, submit nothing
#   ONLY=BasicMotions RUNS="0" bash scripts/run_instance_comparison.sh   # smoke test
#   ADD=piaxp bash scripts/run_instance_comparison.sh    # add a method to complete runs
#   SKIP="piaxp anchors" OUT=results/local_v3/sweep_lux PR_SWEEP=1 bash scripts/run_instance_comparison.sh
#                                         # override the skipped methods and the output folder
#                                         # (here LUX alone, plus ours, which always runs)
#   CUT_POINT=0 SKIP="lore lux anchors" OUT=results/local_pilot/cut0 bash scripts/run_instance_comparison.sh
#                                         # another cut point of the classifier (needs OUT)
#   PIAXP_SWEEP=1 bash scripts/run_instance_comparison.sh  # ours and PIAXp at each of PIAXP_DELTAS,
#                                         # into results/piaxp_sweep (scripts/analyze_piaxp_sweep.py)
#   PR_SWEEP=1 bash scripts/run_instance_comparison.sh     # ours over alpha, PIAXp over delta, Anchors
#                                         # over tau, LUX over its depth, test series only, into
#                                         # results/local_v3/sweep (scripts/plot_pr_sweep.py)
#   T900=anchors bash scripts/run_instance_comparison.sh   # rerun of Anchors (over tau) with the same
#                                         # time limit as every other method, 900 s per series, on
#                                         # the 15 datasets where 300 s cut some series short, into
#                                         # results/local_v3/sweep_t900
#   T900=lore bash scripts/run_instance_comparison.sh      # the same for LORE (600 s before) on
#                                         # PhonemeSpectra, into results/local_v3/fixed_t900
#   (read with plot_pr_sweep.py --override results/local_v3/sweep_t900 --fixed_override
#    results/local_v3/fixed_t900; ours runs in both, and a warning flags any difference to the old
#    arrays' rules, i.e. a different model or series)
#   TIMEOUT=900 bash scripts/run_instance_comparison.sh  # one time limit for LORE, LUX and Anchors
#   SF_ABLATION=1 bash scripts/run_instance_comparison.sh  # ours with and without semantic fidelity
#                                         # (stlrocket_nosf) over the alphas of the sweep, same models
#                                         # and series, into results/local_v3/nosf
#
# Each array task runs one (dataset, run); results go to OUT_DIR/<dataset>_run<r>.*.
# A run whose .done.json exists is skipped, so resubmitting the array only redoes
# unfinished runs. seed = BASE_SEED + run (same model as scripts/run_explanations.sh).
# Every method explains the same MAX_EXPLAINED series of each split (all, if fewer); if
# SAMPLED_MAX_EXPLAINED is set, LORE, LUX and Anchors only the first that many of them. LORE, LUX and
# Anchors run in one process per CPU; per series LORE takes about 8 s with 22 selected formulae,
# 90 s with 500 and 1000 s with 2000, LUX 0.5 s with 22 and 51 s with 321, and Anchors grows about
# as the square of the number of selected formulae (4 s with 17, 114 s with 73; measured with at
# most 3 predicates). A series not explained within its timeout is
# recorded as such, and after MAX_TIMEOUTS consecutive timeouts the method stops for the run.
# Anchors' processes are bounded so that its samples fit in ANCHOR_MEM_GB. Ours and the abductive
# explanations take milliseconds per series. Results are written at the end of a run.
#
# After the array drains:
#   sacct -j <JOBID> -X --format=JobID,State,Elapsed,MaxRSS | grep -v COMPLETED
#   ls OUT_DIR/*.done.json | wc -l      # complete runs

# ============================== configuration ==============================
PROJECT_DIR="/share/ai-lab/adsiega/STLRocket"
VENV="/share/ai-lab/adsiega/STLRocket/env"
# local_comparison/ and pr_sweep/: before the timeout fix (about a third of the runs crashed);
# *_v2/: LORE, LUX and Anchors on only 10 of the 100 series per run (superseded by local_v3/)
OUT_DIR="${PROJECT_DIR}/results/local_v3/fixed"
PIAXP_DELTAS="0.95"
if [[ -n "$PIAXP_SWEEP" ]]; then   # same models and series; only ours and PIAXp, at several deltas
    OUT_DIR="${PROJECT_DIR}/results/piaxp_sweep"
    PIAXP_DELTAS="0.5 0.6 0.7 0.8 0.85 0.9 0.95"
fi

# The 26 datasets and 10 runs of scripts/run_explanations.sh
DATASETS=(
    ArticularyWordRecognition AtrialFibrillation BasicMotions Cricket DuckDuckGeese EigenWorms
    Epilepsy ERing EthanolConcentration FaceDetection FingerMovements HandMovementDirection
    Handwriting Heartbeat Libras LSST MotorImagery NATOPS PEMS-SF PenDigits PhonemeSpectra
    RacketSports SelfRegulationSCP1 SelfRegulationSCP2 StandWalkJump UWaveGestureLibrary
)
SKIP_DEFAULT="stlrocket_nosf piaxp lux anchors"   # fixed array: those three run in the sweep (their defaults included)
[[ -n "$PIAXP_SWEEP" ]] && SKIP_DEFAULT="stlrocket_nosf axp iaxp lore lux anchors"
RUNS=(${RUNS:-0 1 2 3 4 5 6 7 8 9})
[[ -n "$ONLY" ]] && DATASETS=($ONLY)

# Model
DEPTH=2
N_FORMULAS=10000
CV=3
CUT_POINT="${CUT_POINT:-1.0}"   # environment override, e.g. CUT_POINT=0 (needs OUT: see below)
BASE_SEED=0

# Explanations: ours with the defaults of stlrocket.instance_rules.RuleConfig, Anchors with
# the defaults of AnchorTabularExplainer.explain_instance, LORE with the defaults of
# lore_sa.TabularGeneticGeneratorLore. No method has a cap on the length of its explanation:
# each stops by its own rule
MAX_EXPLAINED=100          # series per split
SAMPLED_MAX_EXPLAINED=""   # if set: of those, series explained by LORE, LUX and Anchors (empty: all)
CONFIDENCE=0.95
ANCHOR_THRESHOLD=0.95
ANCHOR_TIMEOUT=300         # seconds per series (local_v3 sweep, fixed and sweep_lux: 300, 600, 900;
LORE_TIMEOUT=600           # TIMEOUT sets all three, the T900 reruns 900 s for each)
LUX_TIMEOUT=900
MAX_TIMEOUTS=8
ANCHOR_MEM_GB=24
SPLITS="test"              # splits whose series are explained
LUX_MAX_DEPTH="inf"        # depth of LUX's tree (inf: no limit, its default)

# Precision-coverage sweep (scripts/plot_pr_sweep.py): ours over alpha, PIAXp over delta,
# Anchors over tau (same grid as delta) and LUX over the depth of its tree, on the same models
# and test series; Anchors' delta and epsilon stay at the library defaults. Every LUX depth is a
# full LUX run: about 5x the time of LUX alone.
if [[ -n "$PR_SWEEP" ]]; then
    OUT_DIR="${PROJECT_DIR}/results/local_v3/sweep"
    CONFIDENCE="0.5 0.7 0.8 0.9 0.95 0.99 0.999"
    PIAXP_DELTAS="0.5 0.6 0.7 0.8 0.85 0.9 0.95"
    ANCHOR_THRESHOLD="$PIAXP_DELTAS"
    LUX_MAX_DEPTH="1 2 3 5 inf"
    SKIP_DEFAULT="stlrocket_nosf axp iaxp lore"
fi
# Semantic-fidelity ablation: ours with (stlrocket@<alpha>) and without (stlrocket_nosf@<alpha>) the
# constraint s >= 0 on the cuts, on the models and test series of the other arrays (same seeds);
# only the model is costly, the rules take milliseconds
if [[ -n "$SF_ABLATION" ]]; then
    OUT_DIR="${PROJECT_DIR}/results/local_v3/nosf"
    CONFIDENCE="0.5 0.7 0.8 0.9 0.95 0.99 0.999"
    SKIP_DEFAULT="axp iaxp piaxp lore lux anchors"
fi
# Reruns with the time limit of LUX for every method (900 s per series): Anchors over tau on the
# datasets where some series hit its 300 s limit, LORE on the only one where it hit 600 s. Same
# models and series as the arrays they replace (same seeds); ours runs as a check
case "${T900:-}" in
    "") ;;
    anchors)
        DATASETS=(NATOPS EigenWorms UWaveGestureLibrary RacketSports EthanolConcentration Cricket
                  PEMS-SF LSST Libras HandMovementDirection Handwriting ArticularyWordRecognition
                  PenDigits FaceDetection PhonemeSpectra)
        OUT_DIR="${PROJECT_DIR}/results/local_v3/sweep_t900"
        CONFIDENCE="0.5 0.7 0.8 0.9 0.95 0.99 0.999"
        ANCHOR_THRESHOLD="0.5 0.6 0.7 0.8 0.85 0.9 0.95"
        SKIP_DEFAULT="stlrocket_nosf axp iaxp piaxp lore lux"
        TIMEOUT="${TIMEOUT:-900}" ;;
    lore)
        DATASETS=(PhonemeSpectra)
        OUT_DIR="${PROJECT_DIR}/results/local_v3/fixed_t900"
        SKIP_DEFAULT="stlrocket_nosf axp iaxp piaxp lux anchors"
        TIMEOUT="${TIMEOUT:-900}" ;;
    *) echo "T900 must be anchors or lore" >&2; exit 1 ;;
esac
[[ -n "$ONLY" ]] && DATASETS=($ONLY)
if [[ -n "$TIMEOUT" ]]; then   # one limit for every sampled explainer
    ANCHOR_TIMEOUT="$TIMEOUT"; LORE_TIMEOUT="$TIMEOUT"; LUX_TIMEOUT="$TIMEOUT"
fi
SKIP="${SKIP-$SKIP_DEFAULT}"   # SKIP from the environment overrides (SKIP="" runs every method)
[[ -n "$OUT" ]] && OUT_DIR="${PROJECT_DIR}/${OUT}"   # OUT: output folder relative to PROJECT_DIR
# another cut point is another model: never into the default folders (cut point 1)
if [[ "$CUT_POINT" != "1.0" && "$CUT_POINT" != "1" && -z "$OUT" ]]; then
    echo "CUT_POINT=$CUT_POINT needs its own OUT folder" >&2
    exit 1
fi

MAX_ARRAY_SIZE=1001   # cluster's MaxArraySize: task ids must be < this
# ===========================================================================

N_D=${#DATASETS[@]}
N_R=${#RUNS[@]}
N_TASKS=$(( N_D * N_R ))

task_command() {  # $1 = task id -> prints the python command
    local id=$1
    local dataset=${DATASETS[$(( id % N_D ))]}
    local run=${RUNS[$(( id / N_D ))]}
    echo python -u scripts/run_instance_comparison.py \
        --datasets "$dataset" --runs "$run" --depth "$DEPTH" --n_formulas "$N_FORMULAS" \
        --cv "$CV" --cut_point "$CUT_POINT" --base_seed "$BASE_SEED" --device cpu \
        --confidence $CONFIDENCE \
        --anchor_threshold $ANCHOR_THRESHOLD --anchor_timeout "$ANCHOR_TIMEOUT" \
        --lore_timeout "$LORE_TIMEOUT" --lux_timeout "$LUX_TIMEOUT" --lux_max_depth $LUX_MAX_DEPTH --max_timeouts "$MAX_TIMEOUTS" --anchor_mem_gb "$ANCHOR_MEM_GB" \
        --max_explained "$MAX_EXPLAINED" $([[ -n "$SAMPLED_MAX_EXPLAINED" ]] && echo --sampled_max_explained "$SAMPLED_MAX_EXPLAINED") --piaxp_delta $PIAXP_DELTAS --splits $SPLITS \
        $([[ -n "$SKIP" ]] && echo --skip $SKIP) \
        $([[ -n "$ADD" ]] && echo --add $ADD) \
        --out_dir "$OUT_DIR"
}

# ---- not inside SLURM: submit (or print) the array ----
if [[ -z "$SLURM_ARRAY_TASK_ID" ]]; then
    if [[ -n "$DRY_RUN" ]]; then
        for (( i = 0; i < N_TASKS; i++ )); do echo "$i: $(task_command $i)"; done
        exit 0
    fi
    if (( N_TASKS > MAX_ARRAY_SIZE )); then
        echo "$N_TASKS tasks exceed MAX_ARRAY_SIZE=$MAX_ARRAY_SIZE" >&2
        exit 1
    fi
    mkdir -p logs/slurm "$OUT_DIR"
    # The task list depends on ONLY and RUNS: pass them to the tasks.
    sbatch --export=ALL,ONLY="$ONLY",RUNS="${RUNS[*]}",ADD="$ADD",PIAXP_SWEEP="$PIAXP_SWEEP",PR_SWEEP="$PR_SWEEP",SKIP="$SKIP",OUT="$OUT",CUT_POINT="$CUT_POINT" --array=0-$(( N_TASKS - 1 )) "$0"
    exit $?
fi

# ---- inside an array task ----
read -r -a CMD <<< "$(task_command "$SLURM_ARRAY_TASK_ID")"

# BLAS/OpenMP and torch otherwise size their pools from the physical node core
# count, not this job's allocation, oversubscribing when tasks share a node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

source "${VENV}/bin/activate"
cd "$PROJECT_DIR" || exit 1

echo "Task ${SLURM_ARRAY_TASK_ID}: ${CMD[*]}"
"${CMD[@]}"
