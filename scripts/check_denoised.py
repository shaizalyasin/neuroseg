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
# A value this close to the top of the stored range counts as sitting on
# the ceiling rather than merely being bright.
SATURATION_MARGIN = 0.999
# Above this fraction of voxels on the ceiling, the cast is wrapping rather
# than a few genuinely bright pixels clipping.
WRAPPED_FRACTION = 1e-4
# A denoiser is meant to remove noise, so the raw and denoised traces of a
# noise-dominated pixel SHOULD disagree. Only treat disagreement as damage
# when the denoised movie also lost most of its temporal range.
KEPT_CONTRAST = 0.25
# How much of the raw map's neuron-to-background separation has to
# survive. Below this the map is flat enough that a quantile
# threshold on it is choosing pixels at random.
KEPT_SEPARATION = 0.5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a denoised movie against the recording it came "
                    "from, before trusting any score computed on it")
    parser.add_argument("--series", nargs="+", default=["00.00"])
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--root", default=None,
                        help="Where denoised_<series>.tif lives "
                             "(default: <output root>/denoise)")
    parser.add_argument("--skip-map", action="store_true",
                        help="Leave out the neighbour-correlation "
                             "comparison, which is the slow part and the "
                             "only one that needs the labels")
    return parser.parse_args()


def describe(stack, ceiling=None):
    """Level, contrast and the baseline the pipeline would divide by.

    `ceiling` is the top of the stored dtype's range when there is one.
    Values sitting on it are reported separately because a cast to an
    unsigned type turns a small negative number into the largest
    representable one, and that failure leaves the median untouched while
    destroying the pixels it hits.
    """
    stack = np.asarray(stack, dtype=np.float64)
    per_pixel_mean = stack.mean(axis=0)
    saturated = (float((stack >= ceiling * SATURATION_MARGIN).mean())
                 if ceiling else 0.0)
    return {
        "min": float(stack.min()),
        "max": float(stack.max()),
        "mean": float(stack.mean()),
        "p99_9": float(np.percentile(stack, 99.9)),
        "saturated": saturated,
        # The pipeline's F0 is a per-pixel baseline, so a shift in this is
        # what moves dF/F even when the picture looks unchanged.
        "baseline": float(np.median(per_pixel_mean)),
        "contrast": float(stack.std(axis=0).mean()),
        # Relative contrast is the scale-free version: an honest denoiser
        # should raise it (less noise, same signal) or hold it.
        "relative": float(stack.std(axis=0).mean()
                          / max(abs(float(stack.mean())), 1e-9)),
    }


def evidence_separation(stack, regions, shape):
    """Does the neighbour-correlation map still tell neurons from background?

    The decisive measurement, because it is the quantity the temporal
    detector actually thresholds. Contrast and trace correlation say
    something changed; this says whether what changed was the evidence.

    A denoiser that smooths spatially as well as temporally makes every
    pixel's trace resemble its neighbours', so the map rises towards 1
    everywhere and flattens. The level looks fine, the traces look
    plausible, and a quantile threshold on a flat map selects essentially
    arbitrary pixels -- which is a score of nearly zero with nothing in the
    logs to explain it.

    Computed on the stack rather than on dF/F. Pearson correlation between
    two pixels is invariant to rescaling either of them, so the per-pixel
    division dF/F performs does not move this; the sliding baseline does,
    but it is the same operation on both arms, so the comparison stays
    like for like.
    """
    from src.segment.correlation import compute_correlation_map

    corr = compute_correlation_map(np.asarray(stack, dtype=np.float32))
    mask = np.zeros(shape, dtype=bool)
    for coords in regions:
        coords = np.asarray(coords)
        if coords.size:
            mask[coords[:, 0].astype(int), coords[:, 1].astype(int)] = True
    if not mask.any() or mask.all():
        return None

    inside = float(corr[mask].mean())
    outside = float(corr[~mask].mean())
    # Scaled by the map's own spread, so a map that is merely shifted is
    # not mistaken for one that has lost its structure.
    spread = float(corr.std())
    return {"inside": inside, "outside": outside, "gap": inside - outside,
            "spread": spread,
            "separation": (inside - outside) / spread if spread else 0.0}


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


def check(series, root, frames, skip_map=False):
    raw, regions, _ = load_neurofinder(series, max_frames=frames)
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

    ceiling = (float(np.iinfo(dtype).max)
               if np.issubdtype(dtype, np.integer) else None)

    n = min(len(raw), len(denoised))
    before = describe(raw[:n])
    after = describe(denoised[:n], ceiling=ceiling)
    agreement = trace_correlation(raw[:n], denoised[:n])

    print(f"\n  {series}  ({n} frames, denoised stored as {dtype})")
    print(f"  {'':<10}{'min':>9}{'max':>10}{'p99.9':>10}{'mean':>9}"
          f"{'baseline':>10}{'contrast':>10}{'rel':>8}{'on ceiling':>12}")
    for name, stats in (("raw", before), ("denoised", after)):
        print(f"  {name:<10}{stats['min']:>9.1f}{stats['max']:>10.1f}"
              f"{stats['p99_9']:>10.1f}{stats['mean']:>9.1f}"
              f"{stats['baseline']:>10.1f}{stats['contrast']:>10.3f}"
              f"{stats['relative']:>8.4f}{stats['saturated']:>11.4%}")
    print(f"  per-pixel trace correlation with the raw movie: "
          f"{agreement:.3f}")

    # The decisive evidence for a wrapped cast. A value that wrapped was a
    # small negative number, and small negative numbers come out of dim
    # pixels -- so if the voxels sitting on the ceiling are DIM in the raw
    # recording, the cast wrapped. If they are the brightest pixels, they
    # are genuine saturation and a different problem.
    where_raw = float("nan")
    if ceiling:
        on_ceiling = np.asarray(denoised[:n]) >= ceiling * SATURATION_MARGIN
        if on_ceiling.any():
            where_raw = float(np.asarray(raw[:n])[on_ceiling].mean())
            print(f"  voxels on the ceiling are {where_raw:.1f} in the raw "
                  f"movie, against a mean of {before['mean']:.1f}")

    maps = {}
    if not skip_map:
        for name, stack in (("raw", raw[:n]), ("denoised", denoised[:n])):
            maps[name] = evidence_separation(stack, regions, raw.shape[1:])
        if maps["raw"] and maps["denoised"]:
            print(f"\n  Neighbour-correlation map, the quantity the temporal"
                  f" detector thresholds")
            print(f"  {'':<10}{'in neurons':>13}{'background':>13}"
                  f"{'gap':>9}{'spread':>9}{'gap/spread':>12}")
            for name in ("raw", "denoised"):
                m = maps[name]
                print(f"  {name:<10}{m['inside']:>13.4f}"
                      f"{m['outside']:>13.4f}{m['gap']:>9.4f}"
                      f"{m['spread']:>9.4f}{m['separation']:>12.2f}")

    return {"series": series, "raw": before, "denoised": after,
            "agreement": agreement, "ceiling_raw_level": where_raw,
            "maps": maps}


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
    wrapped = [r["series"] for r in results
               if r["denoised"]["saturated"] > WRAPPED_FRACTION
               and r["ceiling_raw_level"] < r["raw"]["mean"]]
    # Disagreement alone is not damage: a denoiser is supposed to remove the
    # noise that dominates a single pixel's trace, so the raw and denoised
    # traces of a background pixel SHOULD differ. Only report it when the
    # temporal range collapsed as well.
    smoothed = [r["series"] for r in results
                if r["agreement"] < 0.5
                and r["denoised"]["contrast"]
                < KEPT_CONTRAST * r["raw"]["contrast"]]

    if wrapped:
        print("  Voxels are pinned at the top of the stored range, and they "
              "are DIM\n  in the raw movie: " + ", ".join(wrapped))
        print("  That is an unsigned cast wrapping. Denoising pushes dim "
              "pixels\n  slightly below zero and the cast turns -1 into the "
              "largest value\n  the type holds, so the background becomes "
              "bright spikes. It leaves\n  the median untouched, which is "
              "why the level checks above pass.")
        print("  Fix where the movie is written, not in the pipeline.")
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
    if smoothed:
        print("  Traces disagree with the raw movie AND most of the "
              "temporal range\n  is gone: " + ", ".join(smoothed))
        print("  Disagreement alone would be expected -- removing noise "
              "decorrelates\n  a noise-dominated trace by design -- but "
              "losing the range with it\n  means the signal went too. "
              "Rescaling cannot recover this; it needs\n  different "
              "training settings.")
    # The decisive one, when it was computed. Everything above says the
    # movie changed; this says whether the evidence survived.
    flattened, improved = [], []
    for r in results:
        maps = r.get("maps") or {}
        if not (maps.get("raw") and maps.get("denoised")):
            continue
        before, after = maps["raw"]["separation"], maps["denoised"]["separation"]
        if after < KEPT_SEPARATION * before:
            flattened.append(f"{r['series']} ({before:.2f} -> {after:.2f})")
        elif after > before:
            improved.append(f"{r['series']} ({before:.2f} -> {after:.2f})")

    if flattened:
        print("  The correlation map no longer separates neurons from "
              "background:\n  " + ", ".join(flattened))
        print("  This is the quantity the temporal detector thresholds, so "
              "its score\n  is not measuring evidence any more. A denoiser "
              "that smooths in space\n  as well as time does exactly this: "
              "neighbouring traces become alike,\n  the map rises towards 1 "
              "everywhere, and a quantile threshold on a\n  flat map picks "
              "arbitrary pixels.")
    if improved:
        print("  The correlation map separates neurons BETTER after "
              "denoising:\n  " + ", ".join(improved))
        print("  That is H2a's premise holding. A lower score with this "
              "improving\n  points at the threshold or the region filter, "
              "not at the evidence.")

    if not (wrapped or flat or rescaled or smoothed or flattened):
        print("  Level, contrast and trace shape all survive. A score change")
        print("  between the arms is about the denoising, not about the")
        print("  movie having been altered in some other way.")
        print("\n  Note that raw-to-denoised trace correlation is expected "
              "to be low:\n  a single pixel is noise-dominated and removing "
              "the noise is the point.")


def main():
    args = parse_args()
    root = Path(args.root) if args.root else output_root() / "denoise"
    print("=" * 76)
    print("  Is the denoised movie still the same recording?")
    print("=" * 76)
    print(f"  reading {root}")
    results = [check(series, root, args.frames, skip_map=args.skip_map)
               for series in args.series]
    verdict(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
