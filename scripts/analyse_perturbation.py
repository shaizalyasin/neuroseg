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
  fell. With it, a fall can be attributed: correction held and the detector
  still suffered, or correction broke down and took both with it.

Reads the experiment log only. No GPU, no image data.

    python scripts/analyse_perturbation.py
"""
import argparse
import contextlib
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
# motion_recovery is an artifact of the same mechanism (the residual is
# measured against the displaced mean as well) and is not reported here.
COMPONENTS = ("jitter", "drift", "constant",
              "roundtrip_jitter", "roundtrip_drift")
# In preference order: the first one actually present is used for the summary
# of what resampling costs.
CONTROLS = ("roundtrip_drift", "roundtrip_jitter", "constant")
# The control built from the SAME displacement sequence as each arm, which is
# the only one that can be subtracted seed by seed. Jitter draws independent
# per-frame offsets and drift a ramp along one direction; the two are
# uncorrelated (measured at |r| < 0.02), so a drift round trip prices nothing
# about the jitter arm and pairing against it would cancel nothing while
# reporting a three-seed coincidence as a shrunken error bar.
MATCHED_CONTROL = {"jitter": "roundtrip_jitter", "drift": "roundtrip_drift"}
# A control whose displacement is a fixed offset from the ground truth can
# only be read below this.
OFFSET_CONTROLS = {"constant": CENTROID_THRESHOLD_PX}
MOTION_COMPONENTS = ("jitter", "drift")
# What F1 is made of. A fall in precision and a fall in recall cost it the
# same and mean opposite things, neurons invented against neurons missed,
# and the resampling control turned out to need the distinction.
PARTS = ("precision_centroid", "recall_centroid")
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
    unperturbed run with blank motion fields, which is correct, and means
    the zero point has to be recognised by its absence rather than by a zero.
    It serves as the zero of both components.
    """
    if (record.get("perturbation") or "none") == "none":
        return None, 0.0
    kind = (record.get("motion_kind") or "").strip()
    if kind == "roundtrip":
        # The control round trips whatever displacement it was given, so
        # which field is set says which arm it prices.
        for component, column in (("roundtrip_jitter", "motion_jitter_px"),
                                  ("roundtrip_drift", "motion_drift_px")):
            try:
                value = float(record.get(column) or 0.0)
            except (TypeError, ValueError):
                return None, float("nan")
            if value > 0:
                return component, value
        return None, float("nan")
    # 'constant' displaces by the drift field, since that is the offset
    # main.py hands it.
    for component, column in (("jitter", "motion_jitter_px"),
                              ("drift", "motion_drift_px"),
                              ("constant", "motion_drift_px")):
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
    # Precision and recall alongside the headline metric, for one question
    # the headline cannot answer: whether a fall is missed neurons or
    # invented ones. They cost F1 the same and mean opposite things.
    parts = defaultdict(lambda: defaultdict(list))
    # One value per (amplitude, method, seed), for the paired comparison.
    by_seed = defaultdict(dict)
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

        # The seed sets the shift direction, which is drawn first and so is
        # the same for every arm given the same seed: drift seed 1 and
        # roundtrip seed 1 are byte-identical displacement sequences. That
        # makes the seed a pairing key, and pairing on it cancels the
        # direction, which is the dominant nuisance here, because the
        # direction decides how many frame edges a shift pushes content off.
        try:
            seed = int(record.get("motion_seed"))
        except (TypeError, ValueError):
            seed = None

        # The zero point is shared: with nothing injected the two components
        # are the same run.
        targets = COMPONENTS if component is None else (component,)
        for name in targets:
            points[name][(amplitude, method)].append(value)
            if seed is not None:
                by_seed[name][(amplitude, method, seed)] = value
            for part in PARTS:
                try:
                    component_value = float(record.get(part))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(component_value):
                    parts[name][(amplitude, method, part)].append(
                        component_value)

        if component is not None:
            # Blank on a run with no motion stage, and on a roundtrip,
            # which leaves nothing to recover. Both are expected.
            with contextlib.suppress(TypeError, ValueError):
                recovery[(component, amplitude)].append(
                    float(record.get("motion_recovery")))

    return (points, recovery, parts, by_seed,
            sorted(s for s in seen_series if s))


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


def seeds_at(seed_points, amplitude, baseline):
    """Each seed's kept fraction at one amplitude, for both methods.

    Only seeds that ran both methods: a half-present seed cannot give a gap
    between the detectors, and filling the missing half from the pooled mean
    would reintroduce exactly the variance pairing exists to remove.
    """
    if not seed_points:
        return {}
    found = {}
    for (level, method, seed), value in seed_points.items():
        if level == amplitude and method in METHODS:
            found.setdefault(seed, {})[method] = value
    return {seed: {method: (values[method] / baseline[method]
                            if baseline[method] > 0 else float('nan'))
                   for method in METHODS}
            for seed, values in sorted(found.items())
            if set(values) == set(METHODS)}


def report_component(component, by_point, recovery, metric, ceiling=None,
                     seed_points=None):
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
                       for method in METHODS},
            # Per seed as well as pooled, so an arm and the control can be
            # compared within a seed. The same seed gives both the identical
            # shift direction, which is the nuisance worth cancelling.
            "by_seed": seeds_at(seed_points, entry["amplitude"], baseline)}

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


def excess_over_control(entry, control):
    """A motion arm's gap with the resampling gap subtracted off.

    The quantity the hypothesis is about is how much motion separates the two
    detectors, and the raw gap is not that: injection and correction resample
    every frame, and resampling alone separates them. Subtracting the
    control's gap at the SAME amplitude leaves the part motion is
    responsible for.

    At the same amplitude, not at the control's largest. The control's gap
    turned out to depend strongly on amplitude (+1.0% at 4 px, +13.2% at
    8 px, +31.7% at 16 px on 02.00), so a single figure taken from one end
    of it is wrong everywhere else, and taking it from the far end charged an
    8 px comparison with 16 px of resampling.

    The tolerance is the noise in the difference, which is both arms' seed
    spreads: the control is estimated from three seeds too, and at larger
    amplitudes its own spread is the dominant term.
    """
    gap = entry["kept"]["cellpose"] - entry["kept"]["correlation"]
    control_gap = (control["kept"]["cellpose"]
                   - control["kept"]["correlation"])
    noise = (sum(entry["spread"][method] for method in METHODS)
             + sum(control["spread"][method] for method in METHODS))
    return gap, control_gap, gap - control_gap, noise


def paired_excess(entry, control):
    """The same excess, formed seed by seed before averaging.

    The seed fixes the whole displacement sequence, and how much damage a
    given sequence does varies a lot between draws: at 8 px the drift
    control's own correlation range is a third of its score, larger than the
    effect being tested. For an arm whose control round trips that same
    sequence, that variation is a nuisance the two share rather than real
    uncertainty, so subtracting within a seed cancels it exactly, whatever
    the mechanism behind it.

    ONLY for a matched control. `MATCHED_CONTROL` says which that is, and
    nothing here can check it, so the caller must not pass an unmatched one.
    Jitter and a drift round trip at the same seed are uncorrelated, and
    pairing them cancels nothing while still shrinking a three-seed range by
    chance, which is how an 8 px jitter row came to be reported as settled
    with a tenth of its real noise.

    Returns the per-seed excesses, or None when the two arms do not share at
    least two seeds and there is nothing to pair.
    """
    shared = sorted(set(entry.get("by_seed", {}))
                    & set(control.get("by_seed", {})))
    if len(shared) < 2:
        return None
    excesses = []
    for seed in shared:
        arm = entry["by_seed"][seed]
        reference = control["by_seed"][seed]
        if not all(np.isfinite(v) for v in
                   (*arm.values(), *reference.values())):
            return None
        gap = arm["cellpose"] - arm["correlation"]
        control_gap = reference["cellpose"] - reference["correlation"]
        excesses.append(gap - control_gap)
    return np.asarray(excesses, dtype=float)


VERDICTS = {
    "decomposition": [
        "The decomposition holds: jitter costs the temporal detector more",
        "and drift costs the morphological one more, beyond what resampling",
        "explains. The two components damage different evidence sources,",
        "which is the interaction the hypothesis predicted."],
    "temporal_only": [
        "Only the weaker claim holds: the temporal detector loses more under",
        "both components, so motion hurts it more without the two kinds",
        "separating. Report it as that, not as the decomposition."],
    "morphological_only": [
        "The morphological detector loses more under both, which is the",
        "opposite of the prediction. Check motion_recovery first: if",
        "correction broke down, both detectors are reading a different",
        "recording rather than a noisier one."],
    "reversed": [
        "The interaction runs the wrong way round: drift costs the temporal",
        "detector more and jitter costs the morphological one more. That",
        "refutes the stated mechanism and needs an explanation before it is",
        "reported either way."],
}


def report_sides(entries, amplitude):
    """Which detector moved, not just that they moved apart.

    A gap says the two detectors ended up further apart; it does not say the
    temporal one fell. On 02.00 at 4 px most of it is the morphological
    detector IMPROVING: injecting motion and correcting it dithers the
    sampling grid, which reduces fixed-pattern noise in a time average, and
    that is what Cellpose reads. "Motion damages temporal evidence" and
    "correcting motion improves morphological evidence" predict the same gap
    and are not the same claim, so the two sides are reported apart.
    """
    print(f"\n  Each detector's own change at {amplitude:g} px, beyond "
          f"resampling:")
    print(f"  {'arm':>9}{'correlation':>14}{'cellpose':>11}")
    moved_by_arm = {}
    for name in MOTION_COMPONENTS:
        control = entries[f"control:{name}"]
        moved_by_arm[name] = {
            method: (entries[name]["kept"][method] - control["kept"][method])
            for method in METHODS}
        print(f"  {name:>9}{moved_by_arm[name]['correlation']:>+14.1%}"
              f"{moved_by_arm[name]['cellpose']:>+11.1%}")

    averaged = {method: float(np.mean(
        [moved_by_arm[name][method] for name in MOTION_COMPONENTS]))
        for method in METHODS}
    if averaged["cellpose"] > 0 and averaged["correlation"] < 0:
        share = averaged["cellpose"] / (averaged["cellpose"]
                                        - averaged["correlation"])
        print(f"\n  The gap is {share:.0%} the morphological detector "
              f"improving and\n  {1 - share:.0%} the temporal one degrading. "
              f"Report it as both: a gap\n  driven by one detector getting "
              f"better is not the other being\n  damaged, and the two predict "
              f"the same number.")
    elif averaged["cellpose"] > 0 and averaged["correlation"] > 0:
        print("\n  Both detectors score higher than under resampling alone,"
              "\n  so nothing here was damaged and the gap is a difference"
              "\n  between two improvements. That needs explaining before it"
              "\n  is reported as motion costing either of them anything.")


def verdict_for(gaps):
    """Which of the four outcomes a pair of excesses describes."""
    jitter, drift = gaps["jitter"], gaps["drift"]
    if jitter > 0 and drift < 0:
        return "decomposition"
    if jitter > 0 and drift > 0:
        return "temporal_only"
    if jitter < 0 and drift < 0:
        return "morphological_only"
    return "reversed"


def comparable(arms, controls, destroyed=0.10):
    """Amplitudes every arm and its control reach with the detectors working.

    Every amplitude, not one. The control's cost turned out to depend on
    amplitude, and so does whether motion correction is still holding, so a
    single chosen point hides the thing most worth knowing. A ratio of two
    near-zero scores carries no information, so an amplitude where any arm
    has fallen below `destroyed` is left out rather than compared.

    `arms` and `controls` are keyed alike, so each arm is weighed against its
    own control rather than against a shared one.
    """
    profiles = ([set(arm["profile"]) for arm in arms.values()]
                + [set(control["profile"]) for control in controls.values()])
    shared = sorted(set.intersection(*profiles)) if profiles else []
    rows = []
    for amplitude in shared:
        entries = {name: arm["profile"][amplitude]
                   for name, arm in arms.items()}
        entries.update({f"control:{name}": control["profile"][amplitude]
                        for name, control in controls.items()})
        values = [entry["kept"][method] for entry in entries.values()
                  for method in METHODS]
        if all(np.isfinite(v) and v > destroyed for v in values):
            rows.append((amplitude, entries))
    return rows


def report_control(control, part_points=None):
    """What resampling alone costs, and whether it misses or invents.

    The control earns its own section because it turned out to be the
    largest single effect in this sweep: two resamplings with no motion left
    in the stack cost the temporal detector a third of its score at 16 px
    while the morphological one does not move. Any reading of the motion
    arms that does not subtract this is reporting the measurement.
    """
    name = control["component"]
    ceiling = OFFSET_CONTROLS.get(name)
    print(f"\n  Resampling control ({name}): what the measurement costs with"
          f"\n  no motion left in the stack.")
    print(f"  {'px':>7}{'correlation':>14}{'cellpose':>11}{'gap':>9}"
          f"{'seed spread, corr':>20}")
    for amplitude in sorted(control["profile"]):
        entry = control["profile"][amplitude]
        gap = entry["kept"]["cellpose"] - entry["kept"]["correlation"]
        print(f"  {amplitude:>7g}{entry['kept']['correlation']:>13.1%}"
              f"{entry['kept']['cellpose']:>11.1%}{gap:>+9.1%}"
              f"{entry['spread']['correlation']:>19.1%}")

    if ceiling is not None:
        print(f"\n  Read below {ceiling:g} px only: this control offsets the "
              f"whole field, and\n  past the centroid matching radius it "
              f"reports the radius rather than\n  the blur. The roundtrip arm "
              f"carries no such ceiling.")

    if not part_points:
        return
    rows = []
    for amplitude in sorted(control["profile"]):
        precision, _, _ = summarise(part_points.get(
            (amplitude, "correlation", "precision_centroid"), []))
        recall, _, _ = summarise(part_points.get(
            (amplitude, "correlation", "recall_centroid"), []))
        if np.isfinite(precision) and np.isfinite(recall):
            rows.append((amplitude, precision, recall))
    if not rows:
        return
    print("\n  Does the temporal detector miss neurons or invent them?")
    print(f"  {'px':>7}{'precision':>12}{'recall':>9}")
    for amplitude, precision, recall in rows:
        print(f"  {amplitude:>7g}{precision:>12.3f}{recall:>9.3f}")
    first, last = rows[0], rows[-1]
    lost_precision = first[1] - last[1]
    lost_recall = first[2] - last[2]
    if lost_precision > 2 * max(lost_recall, 1e-9):
        print("  Precision falls and recall holds: resampling makes it invent")
        print("  regions, rather than hiding neurons. Frames are shifted with")
        print("  edge replication, so a band the width of the shift becomes")
        print("  constant, and constant pixels correlate perfectly with their")
        print("  neighbours, which is what the correlation map thresholds "
              "on.")
    elif lost_recall > 2 * max(lost_precision, 1e-9):
        print("  Recall falls and precision holds: resampling blurs the")
        print("  per-pixel time series until real neurons stop correlating,")
        print("  which is the cost the control was meant to measure.")


def main():
    args = parse_args()
    warn_if_paths_unset()

    records = load_runs()
    if not records:
        print("No logged runs found.", file=sys.stderr)
        return 1

    points, recovery, parts, by_seed, series_seen = load_sweep(
        records, args.hypothesis, args.series, args.metric)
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
                                   ceiling=OFFSET_CONTROLS.get(component),
                                   seed_points=by_seed.get(component))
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
    present = [name for name in CONTROLS if name in by_name]
    if not present:
        print("\n  No resampling control was run, so a drop here cannot be "
              "told apart\n  from the cost of resampling the frames twice. "
              "Add the roundtrip arm.")
        return 0
    for name in present:
        report_control(by_name[name], parts.get(name))

    if not set(MOTION_COMPONENTS) <= set(by_name):
        return 0
    arms = {name: by_name[name] for name in MOTION_COMPONENTS}

    # Each arm against a round trip of its OWN displacement where that was
    # run, and against the best available control otherwise, unpaired,
    # because an unmatched control shares no draw to cancel.
    fallback = by_name[present[0]]
    controls, matched = {}, {}
    for name in MOTION_COMPONENTS:
        own = MATCHED_CONTROL.get(name)
        matched[name] = own in by_name
        controls[name] = by_name[own] if matched[name] else fallback
    if not all(matched.values()):
        unmatched = sorted(n for n in MOTION_COMPONENTS if not matched[n])
        print(f"\n  No matched control for {', '.join(unmatched)}: the "
              f"roundtrip arm was not run\n  with that displacement, so its "
              f"rows below are priced against\n  {fallback['component']} and "
              f"cannot be paired. Run it to pair them:")
        for name in unmatched:
            field = "jitter" if name == "jitter" else "drift"
            print(f"    --motion-kind roundtrip --motion-{field} <px>")

    rows = comparable(arms, controls)
    if not rows:
        print("\n  No amplitude is shared by both components and their "
              "controls\n  with every detector still working, so there is "
              "nothing to\n  compare like for like. The controls need the "
              "amplitudes the\n  motion arms use.")
        return 0

    print("\n  Motion's own contribution, at each amplitude an arm and its"
          "\n  control both reach with every detector still working. 'motion'"
          "\n  is the gap the arm opens between the detectors, 'resample' the"
          "\n  gap its control opens at the same amplitude, and 'excess' the "
          "difference:")
    print(f"  {'px':>6}{'arm':>9}{'motion':>9}{'resample':>10}{'excess':>9}"
          f"{'noise':>8}{'paired':>8}")
    decided = {}
    any_paired = False
    for amplitude, entries in rows:
        for name in MOTION_COMPONENTS:
            control = entries[f"control:{name}"]
            gap, control_gap, excess, noise = excess_over_control(
                entries[name], control)
            # Only against a control built from the same displacement.
            # Within a seed the two then shared the whole draw, so
            # subtracting cancels it instead of counting it as noise.
            per_seed = (paired_excess(entries[name], control)
                        if matched[name] else None)
            if per_seed is not None:
                any_paired = True
                excess = float(per_seed.mean())
                noise = float(per_seed.max() - per_seed.min())
            settled = abs(excess) > noise
            if settled:
                decided.setdefault(amplitude, {})[name] = excess
            print(f"  {amplitude:>6g}{name:>9}{gap:>+9.1%}"
                  f"{control_gap:>+10.1%}{excess:>+9.1%}{noise:>8.1%}"
                  f"{'yes' if per_seed is not None else 'no':>8}"
                  + ("" if settled else "   <- inside the noise"))
    if any_paired:
        print("  (paired rows subtract a round trip of the arm's own")
        print("   displacement within each seed, so the draw cancels instead")
        print("   of counting as noise; 'noise' is then the spread of the")
        print("   paired difference. Unpaired rows add both spreads)")
    else:
        print("  (noise is both arms' seed spreads added, which charges the")
        print("   shared shift direction twice. Log motion_seed to pair them)")

    settled = [(amplitude, gaps) for amplitude, gaps in sorted(decided.items())
               if set(gaps) == set(MOTION_COMPONENTS)]
    if not settled:
        print("\n  No amplitude settles both components at once, so the"
              "\n  decomposition is not tested either way by this sweep.")
        partial = {name: amplitude for amplitude, gaps in sorted(decided.items())
                   for name in gaps}
        for name, amplitude in partial.items():
            direction = ("temporal" if decided[amplitude][name] > 0
                         else "morphological")
            print(f"  {name} alone separates them at {amplitude:g} px, "
                  f"against the\n  {direction} detector. One component is "
                  f"not the interaction.")
        return 0

    # The lowest such amplitude, not the highest. Motion correction still
    # holds there and the control's own damage is smallest, so it is the
    # point where the arms differ by motion rather than by how badly
    # everything has broken.
    amplitude, gaps = settled[0]
    print(f"\n  Read at {amplitude:g} px, the lowest amplitude that settles "
          f"both:\n  correction still holds there and the control's own "
          f"damage is\n  smallest, so the arms differ by motion rather than "
          f"by breakdown.")
    if len(settled) > 1:
        others = ", ".join(f"{a:g}" for a, _ in settled[1:])
        print(f"  Also settled at {others} px; the verdict below is checked "
              f"against\n  those before being reported.")

    verdicts = {a: verdict_for(g) for a, g in settled}
    print()
    for line in VERDICTS[verdicts[amplitude]]:
        print(f"  {line}")
    report_sides(dict(rows)[amplitude], amplitude)
    disagreeing = {a: v for a, v in verdicts.items() if v != verdicts[amplitude]}
    if disagreeing:
        print("\n  But it does not hold at every amplitude that settles:")
        for other, name in sorted(disagreeing.items()):
            print(f"    {other:g} px gives instead: {VERDICTS[name][0]}")
        print("  An answer that changes with amplitude is a finding about"
              "\n  amplitude, and has to be reported as one rather than as"
              "\n  the decomposition holding or failing.")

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
