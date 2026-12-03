#!/bin/bash -l
#SBATCH --job-name=neuroseg-motion
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --export=NONE
#SBATCH --array=0-71
#SBATCH --output=logs/%x-%A_%a.out
#
# H2b: does motion degrade temporal evidence faster than morphological
# evidence, and do its two components damage different things?
#
#   sbatch.tinygpu jobs/run_motion.sh
#
# Jitter and drift are injected separately, not as one amplitude: jitter
# breaks a pixel's time series, which the correlation map reads, while drift
# smears a time projection, which Cellpose reads. Injecting them together
# would measure their sum and answer neither question.
#
# Amplitudes are in the units scripts/measure_motion.py reports on the real
# recordings, so each point can be placed against them. Zero skips
# resampling entirely, so that point equals a clean run exactly.
#
# One recording. The comparison is within a recording, between amplitudes,
# so a second one adds a second curve rather than more evidence. 02.00 has
# the most timepoints, which the temporal detector needs to be given a fair
# chance before motion is added.
#
# Three seeds per amplitude: this is the one stage with a random component,
# so here seed spread is a real error bar. The three seeds at zero measure
# GPU non-determinism instead, which is the floor the curve is read against.
#
# Two control arms, because injecting motion and then correcting it
# resamples every frame twice, and that alone costs a correlation map more
# than a time average. `constant` displaces every frame alike; `roundtrip`
# applies an arm's own displacement forwards then backwards. Each motion arm
# needs its OWN round trip, because jitter and drift are uncorrelated at the same
# seed, so one cannot price the other. `constant` is only readable below the
# 5 px matching radius. docs/experiments.md has the full argument and how to
# read an arm against its control.
#
# 3 zero + 2 components x 7 amplitudes x 3 seeds + 3 constant x 3 seeds
# + 2 round trips x 3 amplitudes x 3 seeds = 72 tasks, indices 0-71.
#
# No --mem: TinyGPU allocates RAM per GPU and rejects the flag.
#
# When the array finishes:
#
#   python -c "from src.logger import rebuild_experiments_csv as r; r()"
#   python scripts/analyse_perturbation.py
set -euo pipefail

SERIES="${MOTION_SERIES:-02.00}"

# Measured on the real recordings: median frame-to-frame step runs to about
# 0.6 px and net drift to about 12 px across the 19. The sweep starts below
# the quietest and ends well past the worst, so the curve covers both the
# regime the data actually sit in and the regime where correction fails.
JITTER_LEVELS=(0.25 0.5 1.0 2.0 4.0 8.0 16.0)
DRIFT_LEVELS=(1.0 2.0 4.0 8.0 16.0 32.0 64.0)
# Fractional on purpose; see above. Only the first two are readable: the
# third exceeds the centroid matching radius.
CONSTANT_LEVELS=(0.5 2.5 8.5)
# The amplitudes each round trip prices, shared by both.
ROUNDTRIP_LEVELS=(4.0 8.0 16.0)
SEEDS=(0 1 2)

# The whole sweep as an explicit list, built once and indexed into. Modular
# arithmetic over three nested factors is the kind of thing that silently
# runs the wrong condition and still reports a number.
PLAN=()
for SEED_VALUE in "${SEEDS[@]}"; do
    PLAN+=("both:0.0:0.0:${SEED_VALUE}")
done
for LEVEL in "${JITTER_LEVELS[@]}"; do
    for SEED_VALUE in "${SEEDS[@]}"; do
        PLAN+=("jitter:${LEVEL}:0.0:${SEED_VALUE}")
    done
done
for LEVEL in "${DRIFT_LEVELS[@]}"; do
    for SEED_VALUE in "${SEEDS[@]}"; do
        PLAN+=("drift:0.0:${LEVEL}:${SEED_VALUE}")
    done
done
# The interpolation control. It takes its offset from the drift field because
# `constant` displaces every frame by drift_px along one direction.
for LEVEL in "${CONSTANT_LEVELS[@]}"; do
    for SEED_VALUE in "${SEEDS[@]}"; do
        PLAN+=("constant:0.0:${LEVEL}:${SEED_VALUE}")
    done
done
# The controls with no ceiling, one per motion arm. Each takes the field of
# the arm it prices, because the displacement it applies forwards and
# backwards has to be that arm's own.
for LEVEL in "${ROUNDTRIP_LEVELS[@]}"; do
    for SEED_VALUE in "${SEEDS[@]}"; do
        PLAN+=("roundtrip:0.0:${LEVEL}:${SEED_VALUE}")
    done
done
for LEVEL in "${ROUNDTRIP_LEVELS[@]}"; do
    for SEED_VALUE in "${SEEDS[@]}"; do
        PLAN+=("roundtrip:${LEVEL}:0.0:${SEED_VALUE}")
    done
done

INDEX="${SLURM_ARRAY_TASK_ID:?This script must be submitted as an array job}"
if (( INDEX < 0 || INDEX >= ${#PLAN[@]} )); then
    echo "Array index ${INDEX} is outside 0-$(( ${#PLAN[@]} - 1 ))" >&2
    exit 1
fi

IFS=: read -r KIND JITTER DRIFT SEED <<< "${PLAN[$INDEX]}"

module load python/3.12-conda

export NEUROSEG_DATA="${WORK}/neuroseg/data"
export NEUROSEG_OUTPUT="${WORK}/neuroseg/output"
# Create it rather than assume it exists: $WORK is not always reachable the
# moment a task starts, and the failure is a bare "No such file or directory".
mkdir -p "${NEUROSEG_OUTPUT}"

cd "${WORK}/neuroseg/code"

echo "host        : $(hostname)"
echo "job         : ${SLURM_ARRAY_JOB_ID:-none} task ${INDEX}"
echo "series      : ${SERIES}"
echo "component   : ${KIND}"
echo "jitter      : ${JITTER} px"
echo "drift       : ${DRIFT} px"
echo "motion seed : ${SEED}"
echo "commit      : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started     : $(date --iso-8601=seconds)"
echo

python scripts/preflight.py --series "${SERIES}" --quick
echo

# --fusion none: this compares the two evidence sources against each other
# under motion, and the fused conditions are not part of that comparison.
python -u main.py \
    --series "${SERIES}" \
    --method both \
    --fusion none \
    --projection mean \
    --motion-kind "${KIND}" \
    --motion-jitter "${JITTER}" \
    --motion-drift "${DRIFT}" \
    --motion-seed "${SEED}" \
    --gpu \
    --hypothesis h2b \
    --seed 0 \
    --notes "motion sweep, ${KIND} jitter=${JITTER} drift=${DRIFT} seed=${SEED}"

echo
echo "finished    : $(date --iso-8601=seconds)"
