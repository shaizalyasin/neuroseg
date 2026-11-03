"""Choose the correlation threshold percentile on the training labs only.

The correlation map is the expensive part of a run and does not depend on the
threshold, so `main.py` saves it. This script re-reads the saved maps and
sweeps the threshold over them, which costs seconds and no GPU. Nothing here
touches the image stacks.

The percentile is picked on the training labs and reported separately on the
held-out labs, so the held-out numbers are not used to make the choice.

    python scripts/sweep_threshold.py
    python scripts/sweep_threshold.py --percentiles 88 90 92 94 96 98
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ENV_DATA, ENV_OUTPUT, neurofinder_path, output_root
from src.data_loading import area_bounds_px, pixels_per_micron
from src.evaluate import score
from src.regions import labels_to_regions, regions_from_json
from src.segment.correlation import quantile_threshold, segment_correlation
from src.splits import HELDOUT_LABS, TRAIN_LABS, lab_of

DEFAULT_PERCENTILES = (85.0, 88.0, 90.0, 92.0, 94.0, 96.0, 98.0, 99.0)

# Scale of every training-lab recording. All 14 share it, so within the
# training set an area bound in pixels and one in square microns are the
# same filter; converting introduces no new parameter.
REFERENCE_PIXELS_PER_MICRON = 1.15


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep the correlation threshold over saved maps")
    parser.add_argument("--percentiles", type=float, nargs="+",
                        default=list(DEFAULT_PERCENTILES))
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--max-area", type=int, default=500)
    parser.add_argument("--split", action="store_true",
                        help="Split oversized components instead of "
                             "discarding them. Off by default because it "
                             "measured worse; the flag reproduces that "
                             "comparison")
    parser.add_argument("--physical-area", action="store_true",
                        help="Treat --min-area and --max-area as pixels at "
                             "the training labs' scale and convert them to "
                             "each recording's own scale, so the filter means "
                             "one physical cell size everywhere. Changes "
                             "nothing on the training labs, which all share "
                             "that scale")
    parser.add_argument("--maps", default=None,
                        help="Directory of saved corr_map_*.npy "
                             "(default: <output root>/maps)")
    return parser.parse_args()


def warn_about_unset_paths():
    """Say so when the paths are defaults rather than the ones that were used.

    An unset variable falls back to a directory inside the repository, which
    looks like "the run never happened" rather than "you are looking in the
    wrong place". The job scripts export these themselves, so maps written by
    a job are not where an un-exported shell goes looking for them.
    """
    import os

    missing = [v for v in (ENV_DATA, ENV_OUTPUT) if not os.environ.get(v)]
    for variable in missing:
        print(f"  [warn] {variable} is not set, falling back to a directory "
              f"inside the repository", file=sys.stderr)
    if missing:
        print("  [warn] export it to the path the jobs used, or pass --maps",
              file=sys.stderr)
        print(file=sys.stderr)


def load_maps(directory):
    """Saved correlation maps, by series, with their ground truth."""
    found = {}
    for path in sorted(Path(directory).glob("corr_map_*.npy")):
        series = path.stem.replace("corr_map_", "")
        try:
            regions_file = (neurofinder_path(series) / "regions"
                            / "regions.json")
        except FileNotFoundError:
            print(f"  skipping {series}: dataset not found", file=sys.stderr)
            continue
        info = json.loads((neurofinder_path(series) / "info.json").read_text())
        gt = regions_from_json(json.loads(regions_file.read_text()))
        found[series] = (np.load(path), gt, info)
    return found


def series_area_bounds(args, info):
    """Area bounds for one recording, in its own pixels."""
    if not args.physical_area:
        return args.min_area, args.max_area
    per_px = 1.0 / REFERENCE_PIXELS_PER_MICRON ** 2
    return area_bounds_px(info, args.min_area * per_px,
                          args.max_area * per_px)


def main():
    args = parse_args()
    warn_about_unset_paths()
    directory = Path(args.maps) if args.maps else output_root() / "maps"
    maps = load_maps(directory)
    if not maps:
        print(f"No saved correlation maps under {directory}.\n"
              f"They are written by jobs/run_maps.sh. If that has "
              f"already run, then {ENV_OUTPUT} is pointing somewhere "
              f"other than the directory the jobs wrote to.",
              file=sys.stderr)
        return 1

    print(f"{len(maps)} saved map(s) from {directory}")
    print(f"oversized components {'split' if args.split else 'discarded'}")
    if args.physical_area:
        per_px = 1.0 / REFERENCE_PIXELS_PER_MICRON ** 2
        print(f"area bounds {args.min_area * per_px:.1f}-"
              f"{args.max_area * per_px:.1f} um2, converted per recording:")
        for series, (_, _, info) in sorted(maps.items()):
            low, high = series_area_bounds(args, info)
            print(f"    {series}  {pixels_per_micron(info):>6.4g} px/um  "
                  f"{low:>4}-{high:>5} px")
    else:
        print(f"area bounds {args.min_area}-{args.max_area} px, "
              f"the same pixel count on every recording")
    print()

    # f1[percentile][series]
    f1 = {p: {} for p in args.percentiles}
    for series, (corr_map, gt, info) in maps.items():
        shape = corr_map.shape
        min_area, max_area = series_area_bounds(args, info)
        for percentile in args.percentiles:
            threshold = float(np.percentile(corr_map[np.isfinite(corr_map)],
                                            percentile))
            labels = segment_correlation(corr_map, threshold=threshold,
                                         min_area=min_area,
                                         max_area=max_area,
                                         split_oversized=args.split)
            metrics = score(gt, labels_to_regions(labels), shape=shape)
            f1[percentile][series] = metrics["f1_centroid"]

    report(f1, args.percentiles, sorted(maps))
    return 0


def group(series_list, labs):
    return [s for s in series_list if lab_of(s) in labs]


def report(f1, percentiles, series_list):
    train = group(series_list, TRAIN_LABS)
    heldout = group(series_list, HELDOUT_LABS)

    print("\n" + "=" * 58)
    print("  Mean centroid F1 by threshold percentile")
    print("=" * 58)
    print(f"  {'pct':>5}  {'train':>8}  {'heldout':>8}  {'all':>8}")
    for percentile in percentiles:
        scores = f1[percentile]
        means = []
        for names in (train, heldout, series_list):
            values = [scores[s] for s in names if s in scores]
            means.append(float(np.mean(values)) if values else float("nan"))
        print(f"  {percentile:>5.1f}  {means[0]:>8.3f}  "
              f"{means[1]:>8.3f}  {means[2]:>8.3f}")

    if not train:
        print("\nNo training-lab maps present, so no choice can be made.")
        return

    best = max(percentiles, key=lambda p: np.mean([f1[p][s] for s in train
                                                   if s in f1[p]]))
    print(f"\n  Chosen on training labs only: percentile {best:g}")
    print(f"  Set QUANTILE_PERCENTILE = {best:g} in src/segment/correlation.py")

    print("\n  Per-series F1 at that percentile:")
    for series in series_list:
        where = ("train" if series in train
                 else "heldout" if series in heldout else "excluded")
        print(f"    {series}  {where:<9} {f1[best][series]:.3f}")


if __name__ == "__main__":
    sys.exit(main())
