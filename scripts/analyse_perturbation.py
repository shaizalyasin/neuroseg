"""H2b: do jitter and drift damage different evidence sources?

The motion sweep injects the two components separately, because they are not
the same perturbation. Jitter moves the field frame to frame, so a pixel's
time series stops being one neuron's, which is what the correlation map
reads. Drift moves it slowly, so each pixel still sees one neuron for a long
run but a time projection smears, which is what Cellpose reads.

The prediction is therefore an interaction, not a ranking: the temporal
detector should lose more under jitter, and the morphological detector should
lose more under drift. A result where one detector simply degrades faster
under both would refute the decomposition while leaving the weaker claim
("motion hurts correlation more") intact, and this script reports enough to
tell those two outcomes apart.

Two things make the curves readable rather than merely downward:

- The zero-amplitude runs. With nothing injected the seeds cannot differ, so
  their spread is GPU non-determinism, not motion. That is the floor: a drop
  smaller than it is not a drop.
- `motion_recovery`, logged per run. Without it a curve says only that scores
  fell. With it, a fall can be attributed -- correction held and the detector
  still suffered, or correction broke down and took both with it.

Reads the experiment log only. No GPU, no image data.

    python scripts/analyse_perturbation.py
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import warn_if_paths_unset
from src.evaluate import CENTROID_THRESHOLD_PX
from src.logger import load_runs

METHODS = ("correlation", "cellpose")

# Neither control is a kind of motion. Both exist to price the resampling
# that injection and correction each perform, so that a drop in a motion arm
# can be called motion rather than interpolation.
#
# 'roundtrip' applies the drift arm's own ramp forwards and then backwards:
# two resamplings, the same subpixel phases, no motion left and no offset
# from the ground truth. It is valid at every amplitude.
#
# 'constant' displaces every frame alike. It is valid only while that offset
# stays inside the centroid matching radius. Motion correction registers each
# frame to the stack's own mean, which a constant offset displaces
# identically, so correction detects nothing and the offset survives into the
# detections. Past the radius the arm stops measuring blur and reports the
# radius: both detectors collapse together, to the same value, because the
# failure is in the matching step downstream of both. Its logged
# motion_recovery is an artifact of the same mechanism -- the residual is
# measured against the displaced mean as well -- and is not reported here.
COMPONENTS = ("jitter", "drift", "constant", "roundtrip")
# In preference order: the first one actually present is used.
CONTROLS = ("roundtrip", "constant")
# A control whose displacement is a fixed offset from the ground truth can
# only be read below this.
OFFSET_CONTROLS = {"constant": CENTROID_THRESHOLD_PX}
MOTION_COMPONENTS = ("jitter", "drift")
HYPOTHESIS = "h2b"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read the motion sweep: which evidence source does each "
                    "component of motion damage?")
    parser.add_argument("--hypothesis", default=HYPOTHESIS,
                        help="Tag the sweep was logged under, which is what "
                             "separates its clean runs from every other "
                             "clean run of the same series")
    parser.add_argument("--series", default=None,
                        help="Restrict to one recording (default: whichever "
                             "the sweep used)")
    parser.add_argument("--metric", default="f1_centroid")
    return parser.parse_args()


def amplitude_of(record):
    """The injected amplitude, and which component it belongs to.

    A zero-amplitude task injects nothing, so the pipeline records it as an
    unperturbed run with blank motion fields -- which is correct, and means
    the zero point has to be recognised by its absence rather than by a zero.
    It serves as the zero of both components.
    """
    if (record.get("perturbation") or "none") == "none":
        return None, 0.0
    kind = (record.get("motion_kind") or "").strip()
    # 'constant' displaces by the drift field, since that is the offset
    # main.py hands it.
    for component, column in (("jitter", "motion_jitter_px"),
                              ("drift", "motion_drift_px"),
                              ("constant", "motion_drift_px"),
                              ("roundtrip", "motion_drift_px")):
        if kind == component:
            try:
                return component, float(record.get(column) or 0.0)
            except (TypeError, ValueError):
                return None, float("nan")
    return None, float("nan")


def load_sweep(records, hypothesis, series, metric):
    """Scores grouped by component, amplitude and method."""
    points = defaultdict(lambda: defaultdict(list))
    recovery = defaultdict(list)
    seen_series = set()

    for record in records:
        if (record.get("hypothesis") or "") != hypothesis:
            continue
        method = record.get("method")
        if method not in METHODS:
            continue
        if series and record.get("dataset") != series:
            continue
        try:
            value = float(record.get(metric))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue

        component, amplitude = amplitude_of(record)
        if not np.isfinite(amplitude):
            continue
        seen_series.add(record.get("dataset"))

        # The zero point is shared: with nothing injected the two components
        # are the same run.
        targets = COMPONENTS if component is None else (component,)
        for name in targets:
            points[name][(amplitude, method)].append(value)

        if component is not None:
            try:
                recovery[(component, amplitude)].append(
                    float(record.get("motion_recovery")))
            except (TypeError, ValueError):
                pass

    return points, recovery, sorted(s for s in seen_series if s)


def summarise(values):
    """Mean and spread for a handful of seeds.

    Three seeds do not support a bootstrap, so this reports the mean and the
    full range rather than an interval that would imply more precision than
    three numbers carry.
    """
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan"), 0
    return float(array.mean()), float(array.max() - array.min()), array.size


def report_component(component, by_point, recovery, metric, ceiling=None):
    amplitudes = sorted({amplitude for amplitude, _ in by_point})
    if len(amplitudes) < 2:
        print(f"\n  {component}: only {len(amplitudes)} amplitude(s); "
              f"nothing to compare")
        return None

    print("\n" + "-" * 76)
    print(f"  {component.title()}: {metric} against injected amplitude")
    print("-" * 76)
    print(f"  {'px':>7}{'correlation':>14}{'range':>8}"
          f"{'cellpose':>12}{'range':>8}{'recovery':>11}{'seeds':>7}")

    baseline = {}
    rows = []
    for amplitude in amplitudes:
        line = f"  {amplitude:>7.2f}"
        entry = {"amplitude": amplitude}
        n_seeds = 0
        for method in METHODS:
            mean, spread, count = summarise(by_point.get((amplitude, method),
                                                         []))
            line += f"{mean:>14.3f}{spread:>8.3f}" if method == METHODS[0] \
                else f"{mean:>12.3f}{spread:>8.3f}"
            entry[method] = mean
            entry[f"{method}_spread"] = spread
            n_seeds = max(n_seeds, count)
            if amplitude == 0.0:
                baseline[method] = mean
                baseline[f"{method}_spread"] = spread

        recovered, _, _ = summarise(recovery.get((component, amplitude), []))
        # A control that leaves no residual motion, or whose residual is
        # measured against a reference it displaced too, has no recovery to
        # report. Printing one would read as evidence the offset was removed.
        if ceiling is not None:
            recovered = float("nan")
        line += ("        n/a" if not np.isfinite(recovered)
                 else f"{recovered:>10.1%} ")
        line += f"{n_seeds:>7}"
        entry["recovery"] = recovered
        entry["readable"] = ceiling is None or amplitude < ceiling
        if not entry["readable"]:
            line += "  <- past the matching radius"
        print(line)
        rows.append(entry)

    if not baseline or not all(np.isfinite(baseline.get(m, float("nan")))
                               for m in METHODS):
        print("\n  No zero-amplitude run, so there is no floor to read the "
              "curve against.")
        return None

    floor = max(baseline.get(f"{m}_spread", 0.0) for m in METHODS)
    print(f"\n  Floor from the zero point: {floor:.3f} "
          f"({metric} spread across seeds with nothing injected)")

    print(f"\n  {'px':>7}{'correlation kept':>19}{'cellpose kept':>16}"
          f"{'gap':>8}")
    for entry in rows:
        if entry["amplitude"] == 0.0:
            continue
        kept = {}
        for method in METHODS:
            kept[method] = (entry[method] / baseline[method]
                            if baseline[method] > 0 else float("nan"))
        gap = kept["cellpose"] - kept["correlation"]
        print(f"  {entry['amplitude']:>7.2f}{kept['correlation']:>18.1%}"
              f"{kept['cellpose']:>16.1%}{gap:>+8.1%}"
              + ("" if entry.get("readable", True) else "   <- not readable"))

    readable = [entry for entry in rows
                if entry["amplitude"] > 0.0 and entry.get("readable", True)]
    if not readable:
        print()
        print(f"  Every amplitude in this arm sits past the {ceiling:g} px "
              f"matching radius,")
        print("  so none of it prices resampling. It needs a point below "
              "the radius.")
        return None

    profile = {}
    for entry in rows:
        if entry["amplitude"] == 0.0 or not entry.get("readable", True):
            continue
        profile[entry["amplitude"]] = {
            "kept": {method: (entry[method] / baseline[method]
                              if baseline[method] > 0 else float("nan"))
                     for method in METHODS},
            # Carried alongside so a gap can be weighed against the spread
            # of the seeds that produced it. At some amplitudes one
            # detector's seeds differ by a third of its score, and a gap
            # smaller than that is not a direction.
            "spread": {method: (entry[f"{method}_spread"] / baseline[method]
                                if baseline[method] > 0 else float("nan"))
                       for method in METHODS}}

    final = readable[-1]
    kept = {m: (final[m] / baseline[m] if baseline[m] > 0 else float("nan"))
            for m in METHODS}
    return {"component": component,
            "max_amplitude": final["amplitude"],
            "correlation_kept": kept["correlation"],
            "cellpose_kept": kept["cellpose"],
            "gap": kept["cellpose"] - kept["correlation"],
            "floor": floor,
            "profile": profile}


def matched_comparison(jitter, drift, destroyed=0.10):
    """Compare the two components at one amplitude they both reach.

    Each component's own maximum is the wrong place to compare them: the
    sweeps do not share a top value, and at their extremes both detectors are
    destroyed, where a ratio of two near-zero scores carries no information.
    This takes the largest amplitude present in both sweeps at which neither
    detector has fallen below `destroyed` in either arm, which is the last
    point where the comparison still describes a working pipeline.
    """
    shared = sorted(set(jitter["profile"]) & set(drift["profile"]),
                    reverse=True)
    for amplitude in shared:
        entries = [jitter["profile"][amplitude], drift["profile"][amplitude]]
        values = [entry["kept"][method]
                  for entry in entries for method in METHODS]
        if all(np.isfinite(v) and v > destroyed for v in values):
            return amplitude, entries[0], entries[1]
    return None, None, None


def gap_with_tolerance(entry, control_gap=0.0):
    """How far apart the two detectors are, and how far apart is meaningful.

    Two things have to be cleared before a gap counts as motion separating
    the detectors. The seeds of the same condition already differ, by the two
    detectors' spreads added together, so a gap inside that is a difference
    between runs rather than between conditions. And resampling alone opens a
    gap of its own, which the control measures; a motion arm that only
    reproduces it has added nothing.
    """
    gap = entry["kept"]["cellpose"] - entry["kept"]["correlation"]
    spread = sum(entry["spread"][method] for method in METHODS)
    return gap, spread + abs(control_gap), spread


def main():
    args = parse_args()
    warn_if_paths_unset()

    records = load_runs()
    if not records:
        print("No logged runs found.", file=sys.stderr)
        return 1

    points, recovery, series_seen = load_sweep(records, args.hypothesis,
                                               args.series, args.metric)
    if not points:
        print(f"No runs logged under hypothesis {args.hypothesis!r}. Run "
              f"jobs/run_motion.sh, then rebuild experiments.csv.",
              file=sys.stderr)
        return 1

    print(f"\nMotion sweep on {', '.join(series_seen) or 'unknown'}")
    if len(series_seen) > 1:
        print("  More than one recording is present; the curves are pooled "
              "over them.\n  Pass --series to keep them apart.")

    summaries = []
    for component in COMPONENTS:
        if component not in points:
            continue
        outcome = report_component(component, points[component], recovery,
                                   args.metric,
                                   ceiling=OFFSET_CONTROLS.get(component))
        if outcome:
            summaries.append(outcome)

    print("\n" + "=" * 76)
    print("  The claim: jitter should cost the temporal detector more, and")
    print("  drift should cost the morphological detector more.")
    print("=" * 76)
    measured = {e["component"] for e in summaries}
    if not set(MOTION_COMPONENTS) <= measured:
        print("  Both jitter and drift are needed to test it; measured: "
              f"{', '.join(sorted(measured)) or 'none'}.")
        return 0

    for entry in summaries:
        print(f"  {entry['component']:<8} at {entry['max_amplitude']:>6.2f} px"
              f"   correlation keeps {entry['correlation_kept']:>6.1%},"
              f"   cellpose keeps {entry['cellpose_kept']:>6.1%}")
    print("  (each at its own maximum, which is not a comparison between "
          "them)")

    by_name = {e["component"]: e for e in summaries}
    control = next((by_name[name] for name in CONTROLS if name in by_name),
                   None)
    control_gap = 0.0
    if control is None:
        print("\n  No resampling control was run, so a drop here cannot be "
              "told apart\n  from the cost of resampling the frames twice. "
              "Add the roundtrip arm.")
    else:
        name = control["component"]
        ceiling = OFFSET_CONTROLS.get(name)
        control_gap = control["gap"]
        print(f"\n  Resampling control ({name}), read at "
              f"{control['max_amplitude']:g} px: the temporal detector"
              f"\n  keeps {control['correlation_kept']:.1%} and the "
              f"morphological one {control['cellpose_kept']:.1%}, with no "
              f"motion left in"
              f"\n  the stack. The gap between them, {control_gap:+.1%}, is "
              f"what two resamplings"
              f"\n  alone are worth, and a motion arm has to beat it.")
        if ceiling is not None:
            print(f"\n  Read at {control['max_amplitude']:g} px and no "
                  f"higher: this control offsets the whole field,"
                  f"\n  and past the {ceiling:g} px matching radius it "
                  f"reports the radius rather than"
                  f"\n  the blur. The roundtrip arm carries no such ceiling.")

    if not all(any(e["component"] == c for e in summaries)
               for c in MOTION_COMPONENTS):
        return 0
    jitter = next(e for e in summaries if e["component"] == "jitter")
    drift = next(e for e in summaries if e["component"] == "drift")

    amplitude, jitter_kept, drift_kept = matched_comparison(jitter, drift)
    if amplitude is None:
        print("\n  The two sweeps share no amplitude at which both detectors"
              "\n  still work, so they cannot be compared like for like.")
        return 0

    print(f"\n  Compared at {amplitude:g} px, the largest amplitude both "
          f"sweeps reach\n  with every detector still working:")
    print(f"  {'':<10}{'correlation':>14}{'cellpose':>12}{'gap':>9}"
          f"{'seeds':>8}{'control':>9}{'needs':>8}")
    gaps = {}
    for name, entry in (("jitter", jitter_kept), ("drift", drift_kept)):
        gap, tolerance, spread = gap_with_tolerance(entry, control_gap)
        gaps[name] = (gap, tolerance)
        marker = "" if abs(gap) > tolerance else "   <- inside it"
        print(f"  {name:<10}{entry['kept']['correlation']:>13.1%}"
              f"{entry['kept']['cellpose']:>12.1%}{gap:>+9.1%}"
              f"{spread:>8.1%}{abs(control_gap):>9.1%}{tolerance:>8.1%}"
              f"{marker}")
    print("  (a gap counts only if it beats the seed spread and the gap")
    print("   resampling alone opens, added together)")

    # A gap inside the seed spread is not a direction, so it is not allowed
    # to decide the verdict.
    decided = {name: gap for name, (gap, tolerance) in gaps.items()
               if abs(gap) > tolerance}
    if len(decided) < 2:
        undecided = sorted(set(gaps) - set(decided))
        print(f"\n  {' and '.join(undecided)} separates the two detectors by "
              f"less than the spread\n  between its own seeds plus the gap "
              f"resampling alone opens, so it\n  supports no direction at "
              f"all.")
        if decided:
            name, gap = next(iter(decided.items()))
            loser = "temporal" if gap > 0 else "morphological"
            print(f"  Only {name} does, and it costs the {loser} detector "
                  f"more.\n  That is a weaker claim than the decomposition "
                  f"and should be\n  reported as the one component that "
                  f"separates them.")
        return 0

    jitter = dict(jitter, gap=gaps["jitter"][0])
    drift = dict(drift, gap=gaps["drift"][0])
    print()
    if jitter["gap"] > 0 and drift["gap"] < 0:
        print("  The decomposition holds: jitter hurts the temporal detector")
        print("  more and drift hurts the morphological one more. The two")
        print("  components damage different evidence sources, which is the")
        print("  interaction the hypothesis predicted.")
    elif jitter["gap"] > 0 and drift["gap"] > 0:
        print("  Only the weaker claim holds: the temporal detector loses")
        print("  more under both components, so motion hurts it more without")
        print("  the two kinds separating. Report it as that, not as the")
        print("  decomposition.")
    elif jitter["gap"] < 0 and drift["gap"] < 0:
        print("  The morphological detector loses more under both, which is")
        print("  the opposite of the prediction. Check motion_recovery "
              "first:\n  if correction broke down, both detectors are reading "
              "a different\n  recording rather than a noisier one.")
    else:
        print("  The interaction runs the wrong way round: drift costs the")
        print("  temporal detector more and jitter costs the morphological")
        print("  one more. That refutes the stated mechanism and needs an")
        print("  explanation before it is reported either way.")

    worst = min((e["correlation_kept"], e["cellpose_kept"])
                for e in summaries)
    if all(abs(e["gap"]) <= e["floor"] for e in summaries):
        print("\n  Caveat: every gap is within the zero-point spread, so none"
              "\n  of this is distinguishable from GPU non-determinism.")
    elif min(worst) > 0.95:
        print("\n  Caveat: nothing degraded much at any amplitude tested. The"
              "\n  sweep may not reach far enough to find the breaking point.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
