#!/bin/bash -l
#SBATCH --job-name=neuroseg-h2a
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --export=NONE
#SBATCH --array=0-37
#SBATCH --output=logs/%x-%A_%a.out
#
# H2a: does strengthening temporal evidence help the temporal detector while
# leaving the morphological one alone?
#
#   sbatch.tinygpu jobs/run_denoise.sh    # first: writes the denoised movies
#   sbatch.tinygpu jobs/run_h2a.sh        # then: this
#
# H3 found that Cellpose's activity bias is inherited from its projection: a
# more activity-sensitive input makes it more biased, on 18 of 18 recordings.
# That says the morphological detector reads a time summary and little else.
# H2a is the other direction of the same claim. Denoising adds nothing to a
# time average -- averaging already suppresses noise -- but it does restore a
# single pixel's time series, which is what the correlation map reads. So the
# temporal detector should gain and the morphological one should not, and the
# gap between those two gains is the result.
#
# Self-supervised denoising, so no label enters the manipulation. The
# denoiser is trained on each recording by itself in a separate job; this one
# only runs the pipeline.
#
# BOTH ARMS RUN HERE, rather than comparing against the runs from
# run_all.sh. Those exist and have the same flags, but they were logged under
# h1 with --fusion all, and a pair whose two halves come from different
# submissions differs in more than the movie: a different commit, a different
# node, a different cellpose version. Re-running the raw arm costs 19 tasks
# of about 20 minutes and makes the pair self-contained, which is the whole
# design of H2 -- each recording compared with itself, one thing changed.
#
# Tasks 0-18 are the raw arm, 19-37 the denoised arm, in the series order
# run_all.sh and run_denoise.sh both use. Index + 19 is the same recording's
# other arm.
#
# --fusion none: this compares the two evidence sources against each other
# under denoising, and the fused conditions are not part of that comparison.
#
# No --mem: TinyGPU allocates RAM per GPU and rejects the flag.
#
# When the array finishes:
#
#   python -c "from src.logger import rebuild_experiments_csv as r; r()"
#   python scripts/analyse_denoise.py

set -euo pipefail

# Same 19 series as run_all.sh and run_denoise.sh, in the same order.
SERIES_LIST=(
    00.00 00.01 00.02 00.03 00.04 00.05
    00.06 00.07 00.08 00.09 00.10 00.11
    01.00 01.01
    02.00 02.01
    03.00
    04.00 04.01
)
N_SERIES="${#SERIES_LIST[@]}"

INDEX="${SLURM_ARRAY_TASK_ID:?This script must be submitted as an array job}"
if (( INDEX < 0 || INDEX >= 2 * N_SERIES )); then
    echo "Array index ${INDEX} is outside 0-$(( 2 * N_SERIES - 1 ))" >&2
    exit 1
fi

if (( INDEX < N_SERIES )); then
    ARM="raw"
    SERIES="${SERIES_LIST[$INDEX]}"
else
    ARM="denoised"
    SERIES="${SERIES_LIST[$(( INDEX - N_SERIES ))]}"
fi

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

MOVIE="${NEUROSEG_OUTPUT}/denoise/denoised_${SERIES}.tif"

echo "host        : $(hostname)"
echo "job         : ${SLURM_ARRAY_JOB_ID:-none} task ${INDEX}"
echo "series      : ${SERIES}"
echo "arm         : ${ARM}"
echo "commit      : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started     : $(date --iso-8601=seconds)"
echo

# A missing denoised movie has to stop this task, not fall back to the raw
# recording. Falling back would log a run that claims to be the denoised arm
# and is byte-identical to its own control, and the comparison would read as
# "denoising changes nothing" with nothing to show the difference.
if [[ "${ARM}" == "denoised" && ! -f "${MOVIE}" ]]; then
    echo "No denoised movie at ${MOVIE}" >&2
    echo "Its task in jobs/run_denoise.sh has not finished, or failed." >&2
    echo "Check: sacct -M tinygpu --name=neuroseg-denoise" >&2
    exit 1
fi

python scripts/preflight.py --series "${SERIES}" --quick
echo

# The identifier of the run this task produces, so the table below describes
# THIS run rather than whichever run of the same recording finished last.
# Two arrays touching one series is not hypothetical: it already cost 02.00
# its max-projection table, with no error and no skipped-series message. Here
# the two arms of this very array touch each recording, so it is certain.
UID_FILE="${NEUROSEG_OUTPUT}/uid_${SLURM_ARRAY_JOB_ID:-local}_${INDEX}.txt"

# Every flag below is identical between the two arms. --movie is the only
# difference, and it is the manipulation.
MOVIE_ARGS=()
if [[ "${ARM}" == "denoised" ]]; then
    MOVIE_ARGS=(--movie "${MOVIE}")
fi

python -u main.py \
    --series "${SERIES}" \
    --method both \
    --fusion none \
    --projection mean \
    "${MOVIE_ARGS[@]}" \
    --gpu \
    --hypothesis h2a \
    --seed 0 \
    --uid-file "${UID_FILE}" \
    --notes "h2a ${ARM} arm, array task ${INDEX}"

echo
echo "finished    : $(date --iso-8601=seconds)"

# Per-neuron table, so the gain can be read against how active each neuron
# is. H2a's interesting case is the quiet neurons: if denoising helps the
# temporal detector, it should help it most where the signal was weakest,
# which is exactly the population H3 showed both detectors miss.
python -u scripts/analyse_neurons.py --uid-file "${UID_FILE}"
rm -f "${UID_FILE}"
