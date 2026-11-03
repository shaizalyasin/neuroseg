"""Run both detection methods on a Neurofinder series and score them
against ground truth.

The two methods use independent evidence. Correlation detection reads only
temporal fluctuation; Cellpose reads only morphology. Scoring is
Neurofinder-compatible centroid matching, with IoU matching reported
alongside.
"""
import argparse
import time
from pathlib import Path

import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import output_root
from src.data_loading import load_neurofinder, frame_rate, summarise
from src.data_preprocessing import (BACKGROUND_STAGE, DFF_WINDOW_SECONDS,
                                    motion_correct, preprocess)
from src.evaluate import score
from src.fuse import fuse_decision, fuse_scores, fusion_channels, projections
from src.logger import log_run, new_uid, snr_summary
from src.regions import labels_to_regions, regions_to_labels
from src.segment.cellpose import DEFAULT_MODEL, segment_cellpose
from src.segment.correlation import (QUANTILE_PERCENTILE,
                                     compute_correlation_map,
                                     null_threshold, quantile_threshold,
                                     segment_correlation)
from src.splits import lab_of, split_by_lab
from src.traces import compute_snr, extract_traces, trace_dff
from src.visualize import plot_comparison, plot_segmentation_overlay, plot_traces


def parse_args():
    parser = argparse.ArgumentParser(
        description="Neuron detection baseline on a Neurofinder series")
    parser.add_argument("--series", default="02.00",
                        help="Series name (e.g. 02.00) or path to its directory")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Cap frames (development only; handicaps the "
                             "correlation method, so keep it identical across "
                             "all conditions being compared)")
    parser.add_argument("--method", default="both",
                        choices=["both", "correlation", "cellpose"])
    parser.add_argument("--projection", default="mean", choices=["mean", "max"],
                        help="Projection Cellpose sees. 'mean' keeps the "
                             "morphology channel activity-blind, which H3 "
                             "depends on; 'max' brightens active cells")
    parser.add_argument("--output-dir", default=None,
                        help="Defaults to NEUROSEG_OUTPUT, else ./results")
    parser.add_argument("--no-motion-correct", action="store_true")
    parser.add_argument("--background-stage", default=BACKGROUND_STAGE,
                        choices=["after_dff", "before_dff", "none"],
                        help="Where background subtraction runs. 'before_dff' "
                             "divides by a negative baseline and is kept only "
                             "to reproduce that comparison")
    parser.add_argument("--dff-baseline", default="smoothed",
                        choices=["smoothed", "global", "sliding"],
                        help="dF/F baseline: per-pixel over the whole "
                             "recording after temporal smoothing, without "
                             "smoothing, or the old sliding window")
    parser.add_argument("--dff-window-seconds", type=float,
                        default=DFF_WINDOW_SECONDS,
                        help="Sliding baseline window in SECONDS, converted "
                             "using the recording's rate from info.json. "
                             "Ignored by the global baseline")
    parser.add_argument("--corr-threshold", default=f"q{QUANTILE_PERCENTILE:g}",
                        help="Correlation threshold. 'qP' takes the Pth "
                             "percentile of this recording's own map, keeping "
                             "a fixed fraction of the field; a bare number is "
                             "an absolute cutoff, which does not transfer "
                             "across recordings that differ tenfold in dF/F "
                             "scale; 'null' calibrates against chance "
                             "correlation, which is far below the level "
                             "neuropil reaches and so keeps most of the "
                             "image; 'otsu' assumes the map is bimodal")
    parser.add_argument("--corr-min-area", type=int, default=20)
    parser.add_argument("--corr-max-area", type=int, default=500)
    parser.add_argument("--fusion", default="none",
                        choices=["none", "decision", "channels", "score",
                                 "all"],
                        help="Fusion conditions to run alongside the two "
                             "baselines. 'decision' unions the detections, "
                             "'channels' feeds mean/std/correlation to "
                             "Cellpose as 3 channels, 'score' combines "
                             "Cellpose's probability map with the correlation "
                             "map. Needs --method both")
    parser.add_argument("--fuse-score-weight", type=float, default=0.5,
                        help="Weight on correlation in score-level fusion; "
                             "0 is Cellpose alone, 1 is correlation alone")
    parser.add_argument("--cp-model", default=DEFAULT_MODEL)
    parser.add_argument("--cp-diameter", type=float, default=None)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hypothesis", default="baseline")
    parser.add_argument("--notes", default="")
    parser.add_argument("--from-config", default=None, metavar="PATH",
                        help="Re-run a logged experiment from its "
                             "experiments/configs/config_<uid>.yaml. Every "
                             "other flag is ignored, so the rerun is the "
                             "logged run and not a mixture of the two")
    args = parser.parse_args()
    if args.from_config:
        args = apply_config(args, args.from_config)
    return args


# A logged config records one condition, so the condition name is what says
# which methods to run when reproducing it.
CONDITION_TO_ARGS = {
    "temporal_only": ("correlation", "none"),
    "morphology_only": ("cellpose", "none"),
    "fusion_decision": ("both", "decision"),
    "fusion_channels": ("both", "channels"),
    "fusion_score": ("both", "score"),
}


def apply_config(args, path):
    """Rebuild the arguments of a logged run from its config file.

    This is what makes the per-run config a reproducibility claim rather than
    a record: the file alone is enough to run the experiment again.
    """
    with open(path) as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path} does not contain a config mapping")

    condition = config.get("condition")
    if condition not in CONDITION_TO_ARGS:
        raise ValueError(
            f"Config has condition {condition!r}; expected one of "
            f"{sorted(CONDITION_TO_ARGS)}")
    args.method, args.fusion = CONDITION_TO_ARGS[condition]

    args.series = config["dataset"]
    args.seed = int(config.get("seed", 0))
    args.hypothesis = config.get("hypothesis", "baseline")

    # A run that read every frame is not a capped run, so reproducing it must
    # not pass a cap either.
    loaded = config.get("n_frames_loaded")
    total = config.get("n_frames_total")
    args.max_frames = None if (loaded is None or loaded == total) else int(loaded)

    args.no_motion_correct = not config.get("motion_correct", True)
    args.background_stage = config.get("background_stage", args.background_stage)
    args.dff_baseline = config.get("dff_baseline", args.dff_baseline)
    window = config.get("dff_window_seconds")
    if window not in (None, ""):
        args.dff_window_seconds = float(window)

    for key in ("projection", "cp_model"):
        if config.get(key):
            setattr(args, key, config[key])
    # corr_threshold is logged as the number actually used, so reproducing a
    # run reuses that exact value rather than recalibrating.
    if config.get("corr_threshold") not in (None, ""):
        args.corr_threshold = str(config["corr_threshold"])

    for key, cast in (("cp_diameter", float), ("fuse_score_weight", float),
                      ("corr_min_area", int), ("corr_max_area", int)):
        value = config.get(key)
        if value not in (None, ""):
            setattr(args, key, cast(value))

    args.notes = f"rerun of {config.get('uid', path)}"
    print(f"Reproducing {config.get('uid', path)}: series {args.series}, "
          f"condition {condition}, seed {args.seed}, "
          f"frames {args.max_frames or 'all'}")
    return args


def main():
    args = parse_args()
    np.random.seed(args.seed)

    out_dir = output_root() if args.output_dir is None else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    uid = new_uid()
    started = time.time()
    print(f"\n{'=' * 60}\n  RUN {uid}\n{'=' * 60}\n")

    # Step 1: load. Rate and lab come from info.json, never guessed.
    print("STEP 1: Loading data")
    stack, gt_regions, info = load_neurofinder(args.series,
                                               max_frames=args.max_frames)
    if stack.ndim != 3:
        raise ValueError(f"Need a (T, H, W) stack, got {stack.shape}")
    if not gt_regions:
        raise ValueError(f"No ground truth for {args.series}; "
                         "scoring needs a labelled series")

    rate_hz = frame_rate(info)
    series = info["series"]
    lab = lab_of(series)
    splits = split_by_lab()
    split = ("train" if series in splits["train"]
             else "heldout" if series in splits["heldout"]
             else "excluded")
    shape = stack.shape[1:]
    summarise(stack, f"{series} raw")
    print(f"  Lab: {lab} | split: {split} | rate: {rate_hz} Hz")

    # Step 2: preprocess. Order is frozen: motion, background, dF/F.
    #
    # Motion correction runs here, once, in place, so BOTH evidence paths see
    # the same corrected data. Previously preprocess corrected internally and
    # the projections were taken from the uncorrected stack, so Cellpose was
    # scored on motion-blurred images while correlation was not. Correcting in
    # place also avoids a second full-size stack (~8 GB at full length).
    print("\nSTEP 2: Preprocessing")
    if not args.no_motion_correct:
        print("Motion correction (shared by both paths) ...")
        stack = motion_correct(stack, in_place=True)

    dff = preprocess(
        stack,
        rate_hz=rate_hz,
        do_motion_correct=False,
        background_stage=args.background_stage,
        baseline=args.dff_baseline,
        window_seconds=args.dff_window_seconds,
    )
    summarise(dff, "Preprocessed dF/F")

    # Morphology evidence comes from the raw stack, not dF/F: dF/F suppresses
    # the structure Cellpose keys on. Computed in tiles, since std over an
    # 8000-frame stack would otherwise allocate another full-size array.
    proj = projections(stack)
    projection = proj[args.projection]

    run_corr = args.method in ("both", "correlation")
    run_cp = args.method in ("both", "cellpose")
    run_fusion = args.fusion != "none" and args.method == "both"
    if args.fusion != "none" and args.method != "both":
        print(f"  Note: --fusion {args.fusion} needs both methods; "
              f"skipping fusion because --method is {args.method}")

    shared_config = {
        "hypothesis": args.hypothesis,
        "dataset": series,
        "lab": lab,
        "split": split,
        "seed": args.seed,
        "rate_hz": rate_hz,
        "n_frames_loaded": info["n_frames_loaded"],
        "n_frames_total": info["n_frames_total"],
        "motion_correct": not args.no_motion_correct,
        "background_stage": args.background_stage,
        "dff_baseline": args.dff_baseline,
        "dff_window_seconds": (args.dff_window_seconds
                               if args.dff_baseline != "global" else ""),
        "notes": args.notes,
    }

    results = {}

    # Step 3a: temporal evidence.
    labels_corr = None
    traces_corr = None
    corr_map = None
    cell_probability = None
    if run_corr:
        print("\nSTEP 3a: Correlation segmentation (temporal evidence)")
        # The map is built first: a quantile threshold is read off the
        # finished map, while the null threshold needs the stack. The dF/F
        # stack feeds nothing else -- traces come from the raw stack and the
        # fusion routes use corr_map -- so releasing it here frees ~8 GB
        # before Cellpose runs.
        corr_map = compute_correlation_map(dff)
        mode = args.corr_threshold
        if mode == "null":
            corr_threshold = null_threshold(dff, seed=args.seed)
        del dff

        if mode == "otsu":
            corr_threshold = None
        elif mode.startswith("q"):
            corr_threshold = quantile_threshold(corr_map, float(mode[1:]))
        elif mode != "null":
            corr_threshold = float(mode)

        # Keep the map. It is the expensive part of the run and does not
        # depend on the threshold, so saving it makes every later threshold
        # question answerable offline instead of costing another GPU hour.
        map_dir = out_dir / "maps"
        map_dir.mkdir(parents=True, exist_ok=True)
        np.save(map_dir / f"corr_map_{args.series}.npy",
                corr_map.astype(np.float32))
        labels_corr = segment_correlation(
            corr_map,
            threshold=corr_threshold,
            min_area=args.corr_min_area,
            max_area=args.corr_max_area,
        )
        pred_regions = labels_to_regions(labels_corr)
        metrics = score(gt_regions, pred_regions, shape=shape)
        if labels_corr.max() > 0:
            traces_corr = trace_dff(extract_traces(stack, labels_corr),
                                    rate_hz, args.dff_window_seconds)
            metrics.update(snr_summary(compute_snr(traces_corr)))
        results["correlation"] = (metrics, {
            **shared_config,
            "condition": "temporal_only",
            "method": "correlation",
            "corr_threshold": (corr_threshold if corr_threshold is not None
                               else "otsu"),
            "corr_threshold_mode": args.corr_threshold,
            "corr_min_area": args.corr_min_area,
            "corr_max_area": args.corr_max_area,
        })
        _report("Correlation", metrics)

    # Step 3b: morphological evidence.
    labels_cell = None
    traces_cell = None
    if run_cp:
        print("\nSTEP 3b: Cellpose segmentation (morphological evidence)")
        want_probability = args.fusion in ("score", "all")
        cellpose_output = segment_cellpose(
            projection,
            pretrained_model=args.cp_model,
            diameter=args.cp_diameter,
            use_gpu=args.gpu,
            return_probability=want_probability,
        )
        if want_probability:
            labels_cell, cell_probability = cellpose_output
            map_dir = out_dir / "maps"
            map_dir.mkdir(parents=True, exist_ok=True)
            np.save(map_dir / f"cellprob_{args.series}.npy",
                    cell_probability.astype(np.float32))
        else:
            labels_cell = cellpose_output
        pred_regions = labels_to_regions(labels_cell)
        metrics = score(gt_regions, pred_regions, shape=shape)
        if labels_cell.max() > 0:
            traces_cell = trace_dff(extract_traces(stack, labels_cell),
                                    rate_hz, args.dff_window_seconds)
            metrics.update(snr_summary(compute_snr(traces_cell)))
        results["cellpose"] = (metrics, {
            **shared_config,
            "condition": "morphology_only",
            "method": "cellpose",
            "projection": args.projection,
            "cp_model": args.cp_model,
            "cp_diameter": args.cp_diameter,
        })
        _report("Cellpose", metrics)

    # Step 3c: fusion conditions. Each combines the same two evidence sources
    # by a different mechanism, so agreement between them is a statement about
    # the evidence rather than about one implementation.
    labels_fused = None
    if run_fusion and labels_corr is not None and labels_cell is not None:
        regions_corr = labels_to_regions(labels_corr)
        regions_cell = labels_to_regions(labels_cell)

        if args.fusion in ("decision", "all"):
            print("\nSTEP 3c: Fusion, decision level (union of detections)")
            # Cellpose is primary so its region shapes survive, which the
            # pixel-level inclusion and exclusion scores depend on.
            merged, counts = fuse_decision(regions_cell, regions_corr,
                                           shape=shape)
            print(f"  {counts['n_primary']} cellpose + "
                  f"{counts['n_secondary']} correlation -> {len(merged)} "
                  f"({counts['n_added']} added, "
                  f"{counts['n_duplicate']} duplicates dropped)")
            metrics = score(gt_regions, merged, shape=shape)
            metrics.update({f"fuse_{k}": v for k, v in counts.items()})
            results["fusion_decision"] = (metrics, {
                **shared_config,
                "condition": "fusion_decision",
                "method": "fusion_decision",
                "projection": args.projection,
                "cp_model": args.cp_model,
                "cp_diameter": args.cp_diameter,
            })
            _report("Fusion (decision)", metrics)

        if args.fusion in ("channels", "all"):
            print("\nSTEP 3c: Fusion, input level (3-channel Cellpose)")
            channels = fusion_channels(proj["mean"], proj["std"], corr_map)
            print(f"  Channel stack: {channels.shape} "
                  f"(mean, std, correlation)")
            labels_fused = segment_cellpose(
                channels,
                pretrained_model=args.cp_model,
                diameter=args.cp_diameter,
                use_gpu=args.gpu,
                channel_axis=2,
            )
            fused_regions = labels_to_regions(labels_fused)
            metrics = score(gt_regions, fused_regions, shape=shape)
            if labels_fused.max() > 0:
                traces = trace_dff(extract_traces(stack, labels_fused),
                                   rate_hz, args.dff_window_seconds)
                metrics.update(snr_summary(compute_snr(traces)))
            results["fusion_channels"] = (metrics, {
                **shared_config,
                "condition": "fusion_channels",
                "method": "fusion_channels",
                "cp_model": args.cp_model,
                "cp_diameter": args.cp_diameter,
            })
            _report("Fusion (channels)", metrics)

        if args.fusion in ("score", "all") and cell_probability is not None:
            print("\nSTEP 3c: Fusion, score level "
                  "(cell probability + correlation)")
            combined = fuse_scores(cell_probability, corr_map,
                                   weight=args.fuse_score_weight)
            # Otsu rather than the correlation detector's fixed 0.15: the
            # combined map is on an arbitrary normalised scale, so a threshold
            # tuned for raw correlation values would not transfer.
            labels_score = segment_correlation(
                combined,
                threshold=None,
                min_area=args.corr_min_area,
                max_area=args.corr_max_area,
            )
            score_regions = labels_to_regions(labels_score)
            metrics = score(gt_regions, score_regions, shape=shape)
            if labels_score.max() > 0:
                traces = trace_dff(extract_traces(stack, labels_score),
                                   rate_hz, args.dff_window_seconds)
                metrics.update(snr_summary(compute_snr(traces)))
            results["fusion_score"] = (metrics, {
                **shared_config,
                "condition": "fusion_score",
                "method": "fusion_score",
                "projection": args.projection,
                "cp_model": args.cp_model,
                "fuse_score_weight": args.fuse_score_weight,
                "corr_min_area": args.corr_min_area,
                "corr_max_area": args.corr_max_area,
            })
            _report("Fusion (score)", metrics)

    # Step 4: log one row per condition.
    print("\nSTEP 4: Logging")
    runtime = time.time() - started
    for method, (metrics, config) in results.items():
        log_run(f"{uid}-{method}", {**config, "runtime_s": round(runtime, 1)},
                metrics)

    # Step 5: figures.
    print("\nSTEP 5: Saving figures")
    overlay = np.mean(stack, axis=0)
    gt_labels = regions_to_labels(gt_regions, shape)

    fig, ax = plt.subplots(figsize=(8, 7))
    plot_segmentation_overlay(overlay, gt_labels,
                              title=f"Ground truth ({len(gt_regions)} neurons)",
                              ax=ax)
    _save(fig, out_dir / f"{uid}_ground_truth.png")

    if labels_corr is not None:
        fig, ax = plt.subplots(figsize=(8, 7))
        plot_segmentation_overlay(overlay, labels_corr,
                                  title="Correlation method", ax=ax)
        _save(fig, out_dir / f"{uid}_correlation.png")
        if traces_corr is not None and traces_corr.shape[0] > 0:
            fig = plot_traces(traces_corr, n=10, title="Correlation",
                              save_path=str(out_dir / f"{uid}_traces_correlation.png"))
            plt.close(fig)

    if labels_cell is not None:
        fig, ax = plt.subplots(figsize=(8, 7))
        plot_segmentation_overlay(overlay, labels_cell,
                                  title="Cellpose method", ax=ax)
        _save(fig, out_dir / f"{uid}_cellpose.png")
        if traces_cell is not None and traces_cell.shape[0] > 0:
            fig = plot_traces(traces_cell, n=10, title="Cellpose",
                              save_path=str(out_dir / f"{uid}_traces_cellpose.png"))
            plt.close(fig)

    if labels_corr is not None and labels_cell is not None:
        fig = plot_comparison(overlay, labels_corr, labels_cell,
                              traces_corr, traces_cell,
                              save_path=str(out_dir / f"{uid}_comparison.png"))
        plt.close(fig)

    print(f"\nDONE - {uid} in {runtime:.0f} s")
    print(f"  Output: {out_dir}")


def _report(name: str, metrics: dict) -> None:
    print(f"  {name} vs GT ({metrics['n_pred']} predicted, "
          f"{metrics['n_gt']} labelled):")
    print(f"    centroid 5px : F1 {metrics['f1_centroid']:.3f}  "
          f"precision {metrics['precision_centroid']:.3f}  "
          f"recall {metrics['recall_centroid']:.3f}")
    print(f"    inclusion {metrics['inclusion']:.3f}  "
          f"exclusion {metrics['exclusion']:.3f}")
    print(f"    IoU 0.5      : F1 {metrics['f1_iou50']:.3f}   "
          f"IoU 0.3: F1 {metrics['f1_iou30']:.3f}")


def _save(fig, path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
