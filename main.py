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
from src.data_loading import (frame_rate, load_data, load_neurofinder,
                              summarise)
from src.data_preprocessing import (BACKGROUND_STAGE, DFF_WINDOW_SECONDS,
                                    frame_displacements, motion_correct,
                                    preprocess)
from src.perturb import (MOTION_KINDS, apply_roundtrip, apply_shifts,
                         recovery_fraction, synthetic_shifts)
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

    # H2: the input is changed and every detection stage is left alone, so a
    # recording is compared with itself. Motion degrades the input, a
    # denoised movie improves it; both enter here and nowhere else.
    parser.add_argument("--motion-jitter", type=float, default=0.0,
                        metavar="PX",
                        help="Inject synthetic frame-to-frame motion of this "
                             "median step, in pixels. Measured the way "
                             "scripts/measure_motion.py measures the real "
                             "recordings, so a sweep can be placed against "
                             "them. 0 injects nothing and leaves the stack "
                             "untouched rather than resampling it")
    parser.add_argument("--motion-drift", type=float, default=0.0,
                        metavar="PX",
                        help="Inject synthetic drift of this net end-to-end "
                             "displacement, in pixels")
    parser.add_argument("--motion-kind", default="both", choices=MOTION_KINDS,
                        help="'jitter' and 'drift' inject one component "
                             "alone, which is how the two are told apart: "
                             "jitter breaks a pixel's time series while "
                             "drift smears a projection. 'constant' shifts "
                             "every frame alike, isolating what resampling "
                             "itself costs")
    parser.add_argument("--motion-seed", type=int, default=None,
                        help="Seed for the injected motion. Defaults to "
                             "--seed. This is the one stage with a random "
                             "component, so several seeds per amplitude are "
                             "a real error bar here, unlike elsewhere")
    parser.add_argument("--movie", default=None, metavar="PATH",
                        help="Run on this movie instead of the series' own "
                             "images, keeping its ground truth and "
                             "info.json. For denoised stacks (.tif/.npy). "
                             "The shape must match, or the labels would no "
                             "longer describe the data")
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
    parser.add_argument("--uid-file", default=None, metavar="PATH",
                        help="Write this run's identifier here, so a job can "
                             "tell analyse_neurons.py which run to describe. "
                             "Without it that script takes the newest run "
                             "for the series, which is the wrong one "
                             "whenever two arrays touch the same recording")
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

    # A perturbed run that reproduced as a clean one would be the worst kind
    # of reproducibility failure: it would succeed, and quietly report the
    # wrong experiment. The injected motion is drawn from a seed, so the
    # config carries the seed rather than the displacements.
    # Set unconditionally, never only when the config carries a value. A
    # config with no motion describes a run with no motion, so reproducing it
    # while --motion-jitter happens to be on the command line must still give
    # the clean run; otherwise the rerun is a mixture of the two.
    args.movie = config.get("movie_source") or None
    args.motion_kind = config.get("motion_kind") or "both"
    for key, attribute, cast, absent in (
            ("motion_jitter_px", "motion_jitter", float, 0.0),
            ("motion_drift_px", "motion_drift", float, 0.0),
            ("motion_seed", "motion_seed", int, None)):
        value = config.get(key)
        setattr(args, attribute,
                absent if value in (None, "") else cast(value))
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


# Residual motion is measured on every Nth frame, matching the stride
# scripts/measure_motion.py uses on the real recordings. A full-length pass
# would cost about as much as motion correction itself, for a number that is
# a diagnostic rather than a result.
MOTION_RECOVERY_STRIDE = 10


def add_trace_metrics(metrics, stack, labels, rate_hz, window_seconds):
    """Attach trace SNR to one condition's metrics and return the traces.

    Traces come from the raw stack rather than the dF/F one; `src.traces`
    says why. A detector that found nothing returns None, which is a result
    to log rather than an error.
    """
    if labels.max() == 0:
        return None
    traces = trace_dff(extract_traces(stack, labels), rate_hz, window_seconds)
    metrics.update(snr_summary(compute_snr(traces)))
    return traces


def save_map(out_dir, name, array):
    """Keep an intermediate map, so later questions need no second run.

    The correlation map is the expensive part of a run and does not depend
    on the threshold, which is what lets scripts/sweep_threshold.py answer
    threshold questions offline instead of costing another GPU hour.
    """
    map_dir = out_dir / "maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    np.save(map_dir / f"{name}.npy", np.asarray(array, dtype=np.float32))


def save_overlay(image, labels, title, path):
    """Write one segmentation overlay figure."""
    fig, ax = plt.subplots(figsize=(8, 7))
    plot_segmentation_overlay(image, labels, title=title, ax=ax)
    _save(fig, path)


def perturb_input(stack, args, series):
    """Swap in a different movie, or add motion to this one.

    H2's entire manipulation happens here, before preprocessing, so that
    everything downstream is the untouched pipeline and the only thing that
    differs between a pair of runs is the movie itself.

    Returns
    -------
    stack : np.ndarray
        The movie to run on.
    injected : np.ndarray or None
        (T, 2) displacements that were added, for measuring afterwards how
        much of them motion correction removed.
    record : dict
        What to log, so a perturbed run is never mistaken for a clean one.
    """
    record = {"perturbation": "none", "movie_source": "",
              "motion_jitter_px": "", "motion_drift_px": "",
              "motion_kind": "", "motion_seed": ""}

    if args.movie:
        replacement = load_data(args.movie)
        if replacement.shape != stack.shape:
            raise ValueError(
                f"--movie {args.movie} has shape {replacement.shape} but "
                f"{series} is {stack.shape}. The ground truth describes the "
                "original field, so a different shape cannot be scored "
                "against it.")
        stack = replacement
        record["perturbation"] = "movie"
        record["movie_source"] = str(args.movie)
        print(f"  Movie replaced from {args.movie}")

    wants_motion = args.motion_jitter > 0 or args.motion_drift > 0
    injected = None
    if wants_motion:
        seed = args.seed if args.motion_seed is None else args.motion_seed
        shifts = synthetic_shifts(stack.shape[0],
                                  jitter_px=args.motion_jitter,
                                  drift_px=args.motion_drift,
                                  kind=args.motion_kind, seed=seed)
        if args.motion_kind == "roundtrip":
            stack = apply_roundtrip(stack, shifts, in_place=True)
            # Resampled twice with the drift arm's own subpixel phases, but
            # back on the original coordinates. Nothing is left for motion
            # correction to remove, so the recovery figure is undefined
            # rather than zero, and reporting the ramp as injected would
            # claim a displacement this stack does not carry.
            injected = np.zeros_like(shifts)
        else:
            injected = shifts
            stack = apply_shifts(stack, injected, in_place=True)
        record["perturbation"] = ("movie+motion" if args.movie else "motion")
        record["motion_jitter_px"] = args.motion_jitter
        record["motion_drift_px"] = args.motion_drift
        record["motion_kind"] = args.motion_kind
        record["motion_seed"] = seed
        print(f"  Motion injected: kind {args.motion_kind}, "
              f"jitter {args.motion_jitter:g} px, "
              f"drift {args.motion_drift:g} px, seed {seed}")

    return stack, injected, record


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

    # H2's manipulation, before anything reads the stack. Done here rather
    # than inside preprocess so the perturbed movie is what every later stage
    # sees, exactly as a real recording would be.
    stack, injected_shifts, perturbation = perturb_input(
        stack, args, info["series"])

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

    # How much of the injected motion correction actually removed. Without
    # this a degradation curve says only that scores fell; with it the curve
    # says whether correction held and the detectors still suffered, or
    # whether correction broke down and took both with it.
    if injected_shifts is not None and not args.no_motion_correct:
        stride = MOTION_RECOVERY_STRIDE
        residual = frame_displacements(stack[::stride])
        perturbation["motion_recovery"] = round(
            recovery_fraction(injected_shifts[::stride], residual), 4)
        print(f"  Motion correction removed "
              f"{perturbation['motion_recovery']:.1%} of the injected "
              f"displacement")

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
        **perturbation,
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
        # stack feeds nothing else (traces come from the raw stack and the
        # fusion routes use corr_map), so releasing it here frees ~8 GB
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

        save_map(out_dir, f"corr_map_{args.series}", corr_map)
        labels_corr = segment_correlation(
            corr_map,
            threshold=corr_threshold,
            min_area=args.corr_min_area,
            max_area=args.corr_max_area,
        )
        pred_regions = labels_to_regions(labels_corr)
        metrics = score(gt_regions, pred_regions, shape=shape)
        traces_corr = add_trace_metrics(metrics, stack, labels_corr,
                                        rate_hz, args.dff_window_seconds)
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
            save_map(out_dir, f"cellprob_{args.series}", cell_probability)
        else:
            labels_cell = cellpose_output
        pred_regions = labels_to_regions(labels_cell)
        metrics = score(gt_regions, pred_regions, shape=shape)
        traces_cell = add_trace_metrics(metrics, stack, labels_cell,
                                        rate_hz, args.dff_window_seconds)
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
            add_trace_metrics(metrics, stack, labels_fused,
                              rate_hz, args.dff_window_seconds)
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
            add_trace_metrics(metrics, stack, labels_score,
                              rate_hz, args.dff_window_seconds)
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

    # Written after logging, never before: the file says "this run exists in
    # the log", and a uid handed out for a run that then failed would send
    # the next stage looking for something that was never written.
    if args.uid_file:
        uid_path = Path(args.uid_file)
        uid_path.parent.mkdir(parents=True, exist_ok=True)
        uid_path.write_text(uid)
        print(f"  run identifier -> {uid_path}")

    # Step 5: figures.
    print("\nSTEP 5: Saving figures")
    overlay = np.mean(stack, axis=0)
    gt_labels = regions_to_labels(gt_regions, shape)

    save_overlay(overlay, gt_labels,
                 f"Ground truth ({len(gt_regions)} neurons)",
                 out_dir / f"{uid}_ground_truth.png")

    if labels_corr is not None:
        save_overlay(overlay, labels_corr, "Correlation method",
                     out_dir / f"{uid}_correlation.png")
        if traces_corr is not None and traces_corr.shape[0] > 0:
            fig = plot_traces(traces_corr, n=10, title="Correlation",
                              save_path=str(out_dir / f"{uid}_traces_correlation.png"))
            plt.close(fig)

    if labels_cell is not None:
        save_overlay(overlay, labels_cell, "Cellpose method",
                     out_dir / f"{uid}_cellpose.png")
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
