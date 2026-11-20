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
# Jitter and drift are injected separately, not as one amplitude. They are
# different perturbations: jitter breaks a pixel's time series, which is what
# the correlation map reads, while drift smears a time projection, which is
# what Cellpose reads. Injecting them together would measure their sum and
# answer neither question.
#
# Amplitudes are in the units scripts/measure_motion.py reports on the real
# recordings, so each point can be placed against them rather than being an
# arbitrary pixel count. 0 is the unperturbed run: the code skips resampling
# entirely at zero, so that point equals the clean run exactly rather than
# nearly.
#
# Three seeds per amplitude. This is the one stage of the pipeline with a
# random component, so here seed spread is a real error bar -- unlike the
# rest of the pipeline, where it would be reporting zero. See docs/experiments.md.
#
# One recording, not all 19. The comparison is within a recording, between
# amplitudes, so a second recording adds a second curve rather than more
# evidence for the first. 02.00 is the development set: 8000 frames, the most
# timepoints of any series, which is what the temporal detector needs to be
# given a fair chance before motion is added.
#
# The zero point is run once, not once per component: with nothing injected
# the two components are the same run, and the code skips resampling at zero
# so it is the same run as a clean one too. Its three seeds therefore measure
# GPU non-determinism rather than motion, which is exactly the floor the
# curve needs to be read against -- a drop smaller than the spread at zero is
# not a drop.
#
# Two further arms control for the measurement itself. Injecting motion
# resamples every frame, and motion correction resamples it again; two
# resamplings strip high-frequency detail. That costs a pixel-level
# correlation map more than a time average, which would look exactly like
# "jitter damages temporal evidence" while being an artefact of
# interpolation. A control has to reproduce the two resamplings while leaving
# no motion behind, and whatever gap it opens between the detectors is the
# floor the jitter and drift arms have to beat.
#
# `constant` displaces every frame by the same offset. Its levels carry a
# fractional part deliberately: an integer shift lands on the pixel grid and
# barely interpolates, so a control at 2.0 px would understate the cost,
# while at 2.5 px the interpolation is at its worst.
#
# `constant` alone is not enough, and the first run of this sweep showed why.
# Motion correction registers each frame to the stack's own mean, which a
# constant offset displaces identically, so correction detects nothing and
# the offset survives into the detections. Past the 5 px centroid matching
# radius nothing matches, both detectors collapse to the same value, and the
# arm reports the radius rather than the blur -- while its logged recovery
# reads 99%, because the residual is measured against the displaced mean too.
# Only the two levels below the radius were usable, and the 8.5 px point was
# briefly read as evidence against the jitter arm.
#
# `roundtrip` has no such ceiling. It applies an arm's own displacement
# forwards and then backwards: the same two resamplings with the same
# subpixel phases, no motion left, and the frames back on the original
# coordinates, so the ground truth still describes them at any amplitude.
#
# ONE PER MOTION ARM, not one shared. Jitter draws independent per-frame
# offsets and drift a ramp along one direction, and at the same seed the two
# are uncorrelated (|r| < 0.02 measured), so a drift round trip prices
# nothing about the jitter arm. It also matters for the error bars: the same
# seed gives an arm and a round trip of its own displacement the identical
# shifts, so subtracting within a seed cancels the draw -- the dominant
# nuisance here, since how much damage a given sequence does varies far
# more between draws than between conditions. Pairing against the wrong
# control cancels nothing and still shrinks a three-seed range by chance,
# which made an 8 px jitter row look settled at a tenth of its real noise.
#
# Levels match the amplitudes that matter: 4 px, where Cellpose unexpectedly
# improves, and 8 px, where the drift finding lives, with 16 px to bound both.
#
# 3 zero + 2 components x 7 amplitudes x 3 seeds + 3 constant x 3 seeds
# + 2 round trips x 3 amplitudes x 3 seeds = 72 tasks, indices 0-71. The
# first 63 are already run, so the jitter round trip is indices 63-71:
#
#   sbatch.tinygpu --array=63-71 jobs/run_motion.sh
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
# Create it rather than assume it exists. docs/cluster.md says to make it by
# hand once, so every job quietly depended on that having been done -- and on
# $WORK being reachable at the moment the task starts. Three tasks died 28
# seconds in with a bare "No such file or directory" when nodes came back
# from maintenance before the filesystem was ready.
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
