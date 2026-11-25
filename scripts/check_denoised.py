"""Is a denoised movie still the same recording?

H2a swaps one input and changes nothing else, so the whole comparison rests
on the denoised movie being the same recording with less noise. A denoiser
that also rescales intensities, removes the offset or flattens the traces
breaks that silently: the pipeline runs, every stage succeeds, and the
scores drop for a reason that has nothing to do with evidence sources.

That is not hypothetical. DeepCAD-RT's inference stage normalises its
output over the whole movie before writing it, and dF/F is NOT invariant to
an affine change of intensity -- shifting the offset changes F0, which
changes dF/F0 per pixel by a different factor everywhere. The correlation
map reads those traces directly, so it suffers most, which looks exactly
like "denoising hurt the temporal detector" and is really "the baseline
moved".

    python scripts/check_denoised.py --series 00.00 00.02

Three things are compared on the same frame window:

  level       min, max, mean. An offset or a rescale shows up here.
  contrast    per-pixel temporal standard deviation, averaged over pixels.
              This is the signal the correlation map reads. If denoising
              flattened the traces it collapses, and no threshold choice
              recovers it.
  shape       correlation between the two movies' per-pixel time series.
              Near 1 means the denoiser kept the structure and only changed
              the scale, which is recoverable. Near 0 means it did not.

Reads frames, not labels, and runs on the login node.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import output_root
from src.data_loading import load_neurofinder

# Enough frames for a temporal statistic, few enough to read a 4 GB movie
# on a login node without holding all of it.
FRAMES = 300
# Below this, a per-pixel trace carries no temporal information for the
# correlation map to read, whatever the threshold.
FLAT_CONTRAST = 1e-3


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a denoised movie against the recording it came "
                    "from, before trusting any score computed on it")
    parser.add_argument("--series", nargs="+", default=["00.00"])
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--root", default=None,
                        help="Where denoised_<series>.tif lives "
                             "(default: <output root>/denoise)")
    return parser.parse_args()


def describe(stack):
    """Level, contrast and the baseline the pipeline would divide by."""
    stack = np.asarray(stack, dtype=np.float64)
    per_pixel_mean = stack.mean(axis=0)
    return {
        "min": float(stack.min()),
        "max": float(stack.max()),
        "mean": float(stack.mean()),
        # The pipeline's F0 is a per-pixel baseline, so a shift in this is
        # what moves dF/F even when the picture looks unchanged.
        "baseline": float(np.median(per_pixel_mean)),
        "contrast": float(stack.std(axis=0).mean()),
        # Relative contrast is the scale-free version: an honest denoiser
        # should raise it (less noise, same signal) or hold it.
        "relative": float(stack.std(axis=0).mean()
                          / max(abs(float(stack.mean())), 1e-9)),
    }


def trace_correlation(left, right):
    """Mean per-pixel correlation between the two movies' time series.

    Computed per pixel and averaged, not over the flattened stacks, because
    a stack-wide correlation is dominated by the static image: two movies
    can agree almost perfectly on which pixels are bright while disagreeing
    completely about when they brighten, and only the second matters here.
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    a = left - left.mean(axis=0)
    b = right - right.mean(axis=0)
    denominator = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    valid = denominator > 0
    if not valid.any():
        return float("nan")
    return float(((a * b).sum(axis=0)[valid] / denominator[valid]).mean())


def check(series, root, frames):
    raw, _, _ = load_neurofinder(series, max_frames=frames)
    target = Path(root) / f"denoised_{series}.tif"
    if not target.is_file():
        print(f"  {series}: no denoised movie at {target}")
        return None

    with tifffile.TiffFile(target) as handle:
        shape = handle.series[0].shape
        dtype = handle.series[0].dtype
    denoised = tifffile.imread(target, key=range(min(frames, shape[0])))

    if denoised.shape[1:] != raw.shape[1:]:
        print(f"  {series}: field is {denoised.shape[1:]} but the recording "
              f"is {raw.shape[1:]}")
        return None

    n = min(len(raw), len(denoised))
    before, after = describe(raw[:n]), describe(denoised[:n])
    agreement = trace_correlation(raw[:n], denoised[:n])

    print(f"\n  {series}  ({n} frames, denoised stored as {dtype})")
    print(f"  {'':<12}{'min':>10}{'max':>12}{'mean':>12}"
          f"{'baseline':>12}{'contrast':>12}{'rel':>9}")
    for name, stats in (("raw", before), ("denoised", after)):
        print(f"  {name:<12}{stats['min']:>10.1f}{stats['max']:>12.1f}"
              f"{stats['mean']:>12.1f}{stats['baseline']:>12.1f}"
              f"{stats['contrast']:>12.3f}{stats['relative']:>9.4f}")
    print(f"  per-pixel trace correlation with the raw movie: "
          f"{agreement:.3f}")
    return {"series": series, "raw": before, "denoised": after,
            "agreement": agreement}


def verdict(results):
    print("\n" + "=" * 76)
    results = [r for r in results if r]
    if not results:
        print("  Nothing to compare.")
        return

    flat = [r["series"] for r in results
            if r["denoised"]["relative"] < FLAT_CONTRAST]
    rescaled = [r["series"] for r in results
                if abs(r["denoised"]["baseline"] - r["raw"]["baseline"])
                > 0.1 * max(abs(r["raw"]["baseline"]), 1e-9)]
    decorrelated = [r["series"] for r in results if r["agreement"] < 0.5]

    if flat:
        print("  The denoised traces are flat: " + ", ".join(flat))
        print("  There is no temporal signal left for the correlation map to")
        print("  read, so its score is measuring nothing. Denoising was too")
        print("  aggressive, or the written movie is not what was denoised.")
    if rescaled:
        print("  The baseline moved by more than 10%: " + ", ".join(rescaled))
        print("  dF/F divides by a per-pixel baseline, so the two arms are")
        print("  not running the same computation on the same quantity. The")
        print("  denoised movie has to be put back on the raw movie's scale")
        print("  before the comparison means anything.")
    if decorrelated:
        print("  Traces disagree with the raw movie: "
              + ", ".join(decorrelated))
        print("  The denoiser did not preserve when pixels brighten, which")
        print("  is the evidence H2a claims to be strengthening.")
    if not (flat or rescaled or decorrelated):
        print("  Level, contrast and trace shape all survive. A score change")
        print("  between the arms is about the denoising, not about the")
        print("  movie having been altered in some other way.")


def main():
    args = parse_args()
    root = Path(args.root) if args.root else output_root() / "denoise"
    print("=" * 76)
    print("  Is the denoised movie still the same recording?")
    print("=" * 76)
    print(f"  reading {root}")
    results = [check(series, root, args.frames) for series in args.series]
    verdict(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
