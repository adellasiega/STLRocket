#!/bin/bash
# BUSTLE (baselines.classification.bustle, method "bustle" of scripts/run_comparison.py) on 30 resamples of
# every dataset, as SLURM arrays of scripts/run_comparison.sh, into the same output directory as
# scripts/run_resample_comparison.sh (run r: resample r, seed r). Then:
#   python scripts/plot_comparison.py --res_dir results/comparison_resamples
#
# Budget: each binary BUSTLE run (one per class, one for binary data) stops at the first generation
# boundary past TIME_LIMIT seconds of wall time (default 3600), or after BUSTLE's 50 generations;
# bustle.json records the generations each model reached ("generations", "complete"). A model
# whose initial population alone takes over 3 * TIME_LIMIT is killed and the run has no result.
# Models run in parallel over the task's CPUs (n_jobs / models-at-a-time threads each), so a task
# takes about ceil(K / CPUs) * 1.2 * TIME_LIMIT on K classes.
# Measured (local, 2 threads per model): BasicMotions' initial population of 500 locally-searched
# formulas ~55 s; later generations cost more as formulas grow. Run PART=timing first.
#
# Needs BUSTLE and a JDK >= 11 on the nodes (bustle.py runs java on BustleRunner.java from source):
#   bash scripts/setup_bustle.sh           # once, from PROJECT_DIR: external/bustle
#   BUSTLE_JAVA=/path/to/jdk/bin/java      # if the nodes' default java is missing or a JRE
#
# Usage, from PROJECT_DIR (the environment variables of run_comparison.sh apply):
#   PART=timing bash scripts/run_bustle_comparison.sh             # run 0 of 3 datasets, to set TIME_LIMIT
#   bash scripts/run_bustle_comparison.sh                         # main and phoneme
#   PART=main bash scripts/run_bustle_comparison.sh               # one part: timing, main, phoneme or eigen
#   TIME_LIMIT=1800 bash scripts/run_bustle_comparison.sh         # another budget per binary model
#   DRY_RUN=1 bash scripts/run_bustle_comparison.sh               # print the commands
#   MAIN_SBATCH="--time=2-00:00:00" ...                           # extra options per part:
#                                                                 # MAIN_SBATCH, PHONEME_SBATCH, EIGEN_SBATCH
# Results are per (dataset, resample) and complete runs are skipped, so resubmitting redoes only
# the unfinished ones.

PROJECT_DIR="/share/ai-lab/adsiega/STLRocket"
export OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/comparison_resamples}"
export RESAMPLE=1
export RUNS="${RUNS:-$(seq -s ' ' 0 29)}"
export METHODS="bustle"
TIME_LIMIT="${TIME_LIMIT:-3600}"
export EXTRA_ARGS="--bustle_time_limit ${TIME_LIMIT} ${EXTRA_ARGS:-}"
PART="${PART:-default}"
HERE="$(dirname "$0")"

MAIN_DATASETS="ArticularyWordRecognition AtrialFibrillation BasicMotions Cricket
    DuckDuckGeese Epilepsy EthanolConcentration ERing FaceDetection
    FingerMovements HandMovementDirection Handwriting Heartbeat Libras LSST
    MotorImagery NATOPS PenDigits PEMS-SF RacketSports
    SelfRegulationSCP1 SelfRegulationSCP2 StandWalkJump UWaveGestureLibrary"

case "$PART" in default|timing|main|phoneme|eigen) ;; *) echo "PART must be timing, main, phoneme or eigen" >&2; exit 1 ;; esac

if [[ -z "$DRY_RUN" ]] && [[ ! -f "${BUSTLE_HOME:-${PROJECT_DIR}/external/bustle}/target/STLRuleEvolutionaryInference.jar" ]]; then
    echo "BUSTLE is not installed; from ${PROJECT_DIR} run: bash scripts/setup_bustle.sh" >&2
    exit 1
fi

# ONLY restricts every part to the given datasets; a part with none of them is skipped
ONLY_ALL="$ONLY"
submit() {  # $1 = datasets of the part, $2 = sbatch options
    local d sel=()
    for d in $1; do
        [[ -z "$ONLY_ALL" || " $(echo $ONLY_ALL) " == *" $d "* ]] && sel+=("$d")
    done
    (( ${#sel[@]} )) || return 0
    ONLY="${sel[*]}" SBATCH_EXTRA="$2" bash "$HERE/run_comparison.sh" || exit $?
}

if [[ "$PART" == "timing" ]]; then
    RUNS="0" submit "BasicMotions Epilepsy SelfRegulationSCP1" \
        "--job-name=stl_bustle_t --cpus-per-task=4 --time=1-00:00:00 ${MAIN_SBATCH:-}"
fi
if [[ "$PART" == "default" || "$PART" == "main" ]]; then
    submit "$MAIN_DATASETS" "--job-name=stl_bustle --cpus-per-task=4 --time=2-00:00:00 ${MAIN_SBATCH:-}"
fi
if [[ "$PART" == "default" || "$PART" == "phoneme" ]]; then
    submit "PhonemeSpectra" "--job-name=stl_bustle_ph --cpus-per-task=16 --time=2-00:00:00 ${PHONEME_SBATCH:-}"
fi
if [[ "$PART" == "eigen" ]]; then
    submit "EigenWorms" "--job-name=stl_bustle_ew --cpus-per-task=4 --time=2-00:00:00 ${EIGEN_SBATCH:-}"
fi
