"""Verify that runs differing only by seed produce identical results.

The detection pipeline has no stochastic component, so seeds should change
nothing. That is a claim worth testing rather than asserting: if a future
change introduces randomness, the experiment log would quietly stop being
reproducible and this is what catches it.

    python check_determinism.py --series 02.00
"""
import argparse
import sys
from pathlib import Path
from collections import defaultdict

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.logger import load_runs

# Metrics that must match exactly across seeds.
COMPARED = [
    "f1_centroid", "precision_centroid", "recall_centroid",
    "inclusion", "exclusion", "n_pred", "n_matched_centroid",
    "f1_iou50", "f1_iou30",
]

# Fields expected to differ between runs of the same experiment.
IGNORED = {"uid", "timestamp", "seed", "runtime_s", "slurm_job_id", "notes"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check that seeds do not change results")
    parser.add_argument("--series", default=None, help="Restrict to one series")
    parser.add_argument("--min-seeds", type=int, default=2,
                        help="Groups with fewer seeds than this are skipped")
    return parser.parse_args()


def group_key(record):
    """Everything that defines an experiment apart from the seed."""
    return (
        record.get("dataset"),
        record.get("condition"),
        record.get("n_frames_loaded"),
        record.get("background_stage"),
        record.get("dff_baseline"),
        record.get("dff_window_seconds"),
        record.get("projection"),
        record.get("cp_diameter"),
    )


def main():
    args = parse_args()
    records = [r for r in load_runs()
               if args.series is None or r.get("dataset") == args.series]
    if not records:
        print("No runs found." + (f" (series {args.series})" if args.series else ""))
        return 1

    groups = defaultdict(dict)
    for record in records:
        seed = record.get("seed")
        if seed is None:
            continue
        # Keep one run per seed; a later rerun of the same seed replaces it.
        groups[group_key(record)][seed] = record

    comparable = {k: v for k, v in groups.items() if len(v) >= args.min_seeds}
    if not comparable:
        print(f"No experiment has {args.min_seeds} or more seeds yet.")
        print("Run jobs/run_seeds.sh to produce them.")
        return 1

    print(f"Comparing {len(comparable)} experiment(s) across seeds\n")
    mismatches = []

    for key, by_seed in sorted(comparable.items(), key=lambda kv: str(kv[0])):
        dataset, condition = key[0], key[1]
        seeds = sorted(by_seed)
        reference = by_seed[seeds[0]]

        differing = []
        for metric in COMPARED:
            values = {s: by_seed[s].get(metric) for s in seeds}
            distinct = {repr(v) for v in values.values()}
            if len(distinct) > 1:
                differing.append((metric, values))

        status = "identical" if not differing else "DIFFERS"
        print(f"  {dataset} {condition:<18} seeds {seeds}  {status}")
        if differing:
            mismatches.append((dataset, condition, differing))
            for metric, values in differing:
                print(f"      {metric}: " +
                      ", ".join(f"seed {s}={v}" for s, v in values.items()))
        else:
            print(f"      f1_centroid = {reference.get('f1_centroid')}, "
                  f"n_pred = {reference.get('n_pred')}")

    print()
    if mismatches:
        print(f"{len(mismatches)} experiment(s) differ between seeds.")
        print("The pipeline was expected to be deterministic, so either a "
              "stochastic step was introduced or the runs differ in something "
              "other than the seed.")
        return 1

    print("All compared experiments are identical across seeds.")
    print("The pipeline is deterministic, so the seed axis carries no "
          "variance. Report uncertainty from variation across recordings and "
          "from bootstrapping over neurons instead.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
