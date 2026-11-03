"""Per-neuron bookkeeping shared by the fusion and activity-bias questions.

Both need the same table: one row per labelled neuron, carrying how active it
is and which methods detected it. The fusion question reads the detection
columns (do the methods miss the same neurons, or different ones?); the
activity-bias question reads activity against those same columns (does a
method's detection rate depend on how active a neuron is?).

Activity is measured from raw ROI mean traces converted by `trace_dff`, never
from the per-pixel dF/F stack: raw data here is photon-starved, so a single
pixel's baseline is ill-defined while an ROI average is not.
"""
import numpy as np
from scipy.special import expit

from src.regions import region_centroids
from src.traces import extract_traces, trace_dff

EVENT_THRESHOLD_SIGMA = 3.0
EVENT_MIN_FRAMES = 2

# Scale factor making the median absolute deviation a consistent estimator of
# the standard deviation for normally distributed noise.
_MAD_TO_SIGMA = 1.4826


def robust_sigma(traces: np.ndarray) -> np.ndarray:
    """Noise level per trace, via median absolute deviation.

    MAD rather than a plain standard deviation because the transients we are
    trying to detect would otherwise inflate the very noise estimate used to
    detect them.

    Parameters
    ----------
    traces : np.ndarray
        (N, T) dF/F traces.

    Returns
    -------
    np.ndarray
        (N,) noise estimate. Never zero, so it is safe to divide by.
    """
    if traces.size == 0:
        return np.zeros(len(traces), dtype=np.float64)

    median = np.median(traces, axis=1, keepdims=True)
    mad = np.median(np.abs(traces - median), axis=1)
    sigma = mad * _MAD_TO_SIGMA
    # A flat trace has MAD 0; fall back to something tiny but positive.
    floor = np.finfo(np.float64).tiny
    return np.maximum(sigma.astype(np.float64), floor)


def count_events(traces: np.ndarray,
                 sigma: np.ndarray = None,
                 threshold_sigma: float = EVENT_THRESHOLD_SIGMA,
                 min_frames: int = EVENT_MIN_FRAMES) -> np.ndarray:
    """Number of transients per trace.

    An event is a run of at least `min_frames` consecutive samples above
    `threshold_sigma` times the trace's own noise level, counted once however
    long it lasts.

    Parameters
    ----------
    traces : np.ndarray
        (N, T) dF/F traces.
    sigma : np.ndarray, optional
        Precomputed per-trace noise; computed if omitted.
    threshold_sigma : float
        Detection threshold in units of the trace's noise.
    min_frames : int
        Minimum duration, which rejects single-sample spikes.

    Returns
    -------
    np.ndarray
        (N,) event counts.
    """
    if traces.size == 0:
        return np.zeros(len(traces), dtype=np.int64)

    if sigma is None:
        sigma = robust_sigma(traces)

    median = np.median(traces, axis=1, keepdims=True)
    above = traces > (median + threshold_sigma * sigma[:, None])

    counts = np.zeros(len(traces), dtype=np.int64)
    for index, row in enumerate(above):
        if not row.any():
            continue
        # Count runs by looking at rising edges, then drop runs that are
        # shorter than min_frames.
        padded = np.concatenate([[False], row, [False]])
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        counts[index] = int(np.count_nonzero((ends - starts) >= min_frames))
    return counts


def neuron_activity(stack: np.ndarray,
                    regions: list,
                    rate_hz: float,
                    window_seconds: float = 4.0) -> dict:
    """Activity measures for every labelled neuron.

    Parameters
    ----------
    stack : np.ndarray
        RAW (T, H, W) stack, not dF/F.
    regions : list of np.ndarray
        Ground-truth regions.
    rate_hz : float
        Frame rate from info.json.
    window_seconds : float
        Baseline window for the trace dF/F.

    Returns
    -------
    dict
        Arrays keyed by measure, each of length len(regions): 'peak_dff',
        'n_events', 'event_rate_hz', 'noise_sigma', 'mean_dff', 'area_px',
        plus 'traces' holding the (N, T) dF/F traces themselves.
    """
    from src.regions import regions_to_labels
    import warnings

    if not regions:
        empty = np.zeros(0)
        return {"peak_dff": empty, "n_events": empty.astype(np.int64),
                "event_rate_hz": empty, "noise_sigma": empty,
                "mean_dff": empty, "area_px": empty.astype(np.int64),
                "traces": np.zeros((0, stack.shape[0]), dtype=np.float32)}

    # Overlapping ground truth would lose pixels in a label image; the warning
    # is expected here and the effect is marginal for a mean trace.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = regions_to_labels(regions, stack.shape[1:])

    raw_traces = extract_traces(stack, labels)
    dff = trace_dff(raw_traces, rate_hz, window_seconds=window_seconds)

    sigma = robust_sigma(dff)
    n_events = count_events(dff, sigma=sigma)
    duration_s = stack.shape[0] / rate_hz

    return {
        "peak_dff": dff.max(axis=1),
        "n_events": n_events,
        "event_rate_hz": n_events / duration_s,
        "noise_sigma": sigma,
        "mean_dff": dff.mean(axis=1),
        "area_px": np.array([len(r) for r in regions], dtype=np.int64),
        "traces": dff,
    }


def detection_flags(n_neurons: int, matches: list) -> np.ndarray:
    """Which ground-truth neurons a method detected.

    Parameters
    ----------
    n_neurons : int
        Number of ground-truth neurons.
    matches : list
        Per-neuron matched prediction index or None, as returned by
        `src.evaluate.centroid_scores`.

    Returns
    -------
    np.ndarray
        (n_neurons,) boolean array.
    """
    flags = np.zeros(n_neurons, dtype=bool)
    for index, match in enumerate(matches[:n_neurons]):
        flags[index] = match is not None
    return flags


def neuron_table(regions: list, activity: dict, detections: dict) -> list:
    """One row per labelled neuron, for both questions.

    Parameters
    ----------
    regions : list of np.ndarray
        Ground-truth regions.
    activity : dict
        From `neuron_activity`.
    detections : dict
        {method_name: matches list}.

    Returns
    -------
    list of dict
        Rows with neuron id, centroid, area, activity measures and one
        `detected_<method>` column per method.
    """
    centres = region_centroids(regions)
    rows = []

    flags = {name: detection_flags(len(regions), matches)
             for name, matches in detections.items()}

    for index in range(len(regions)):
        row = {
            "neuron": index + 1,
            "centroid_y": float(centres[index, 0]),
            "centroid_x": float(centres[index, 1]),
            "area_px": int(activity["area_px"][index]),
            "peak_dff": float(activity["peak_dff"][index]),
            "n_events": int(activity["n_events"][index]),
            "event_rate_hz": float(activity["event_rate_hz"][index]),
            "noise_sigma": float(activity["noise_sigma"][index]),
            "mean_dff": float(activity["mean_dff"][index]),
        }
        for name in detections:
            row[f"detected_{name}"] = bool(flags[name][index])
        rows.append(row)
    return rows


def detection_summary(detections: dict, n_neurons: int) -> dict:
    """How two methods' detections overlap.

    This is the fusion premise stated as four numbers, and `neither` is what
    no combination of these two methods can reach.

    The number that actually decides H1 is `gain_over_best`: how much recall a
    perfect fusion would add *over the better single method*. That is the
    neurons found only by the weaker method, which is much smaller than the
    disjoint fraction. If method A finds everything B finds plus more, the
    disjoint fraction can look large while fusion gains nothing over A.

    Parameters
    ----------
    detections : dict
        {method_name: matches list}. Exactly two methods.
    n_neurons : int
        Number of ground-truth neurons.

    Returns
    -------
    dict
        Counts and fractions: both, only_<a>, only_<b>, neither,
        union_recall, and the per-method recalls for comparison.
    """
    if len(detections) != 2:
        raise ValueError(
            f"detection_summary compares exactly two methods, got "
            f"{len(detections)}: {sorted(detections)}")

    (name_a, matches_a), (name_b, matches_b) = detections.items()
    found_a = detection_flags(n_neurons, matches_a)
    found_b = detection_flags(n_neurons, matches_b)

    both = int(np.count_nonzero(found_a & found_b))
    only_a = int(np.count_nonzero(found_a & ~found_b))
    only_b = int(np.count_nonzero(~found_a & found_b))
    neither = int(np.count_nonzero(~found_a & ~found_b))
    union = both + only_a + only_b

    divisor = n_neurons if n_neurons else 1
    recall_a = (both + only_a) / divisor
    recall_b = (both + only_b) / divisor
    union_recall = union / divisor

    return {
        "n_gt": n_neurons,
        "both": both,
        f"only_{name_a}": only_a,
        f"only_{name_b}": only_b,
        "neither": neither,
        f"recall_{name_a}": recall_a,
        f"recall_{name_b}": recall_b,
        "union_recall": union_recall,
        "disjoint_fraction": (only_a + only_b) / divisor,
        "gain_over_best": union_recall - max(recall_a, recall_b),
        "best_method": name_a if recall_a >= recall_b else name_b,
        "unreachable": neither / divisor,
    }


def logistic_bias(activity: np.ndarray, detected: np.ndarray,
                  standardise: bool = True,
                  covariates: np.ndarray = None) -> dict:
    """Logistic regression of detection outcome on activity score.

    The fitted slope is the activity-bias statistic: positive means a method
    is more likely to detect more active neurons. A method reading only
    morphology should sit near zero.

    Activity is standardised by default so the slope reads as the change in
    log-odds per standard deviation of activity, which is comparable across
    methods and across recordings with different activity ranges.

    Fitted by Newton-Raphson on the log-likelihood rather than pulling in a
    modelling dependency; the problem is two-parameter and well conditioned.

    Parameters
    ----------
    activity : np.ndarray
        (N,) activity score per labelled neuron.
    detected : np.ndarray
        (N,) boolean, whether the method detected that neuron.
    standardise : bool
        Express the slope per standard deviation of activity.
    covariates : np.ndarray, optional
        (N,) or (N, k) of nuisance variables to adjust for. The returned
        slope is then the activity coefficient holding these fixed.

        This matters for the comparison between methods. A detector that
        misses dim, small cells will look activity-biased, because dim small
        cells are also less active -- activity stands in for visibility.
        Adjusting for size and brightness separates a genuine activity
        dependence from that confound.

    Returns
    -------
    dict
        'slope', 'intercept', 'n', 'detection_rate', 'converged', and
        'covariate_slopes' (empty without covariates).
        Slope is NaN when it is not identifiable (all detected, or none).

        Perfectly separable data -- every neuron above some activity detected
        and every one below it missed -- has no finite maximum-likelihood
        slope. The fit then returns a large slope with `converged` False,
        which should be read as "bias too strong to quantify from this
        sample", not as a failure.
    """
    x = np.asarray(activity, dtype=np.float64).ravel()
    y = np.asarray(detected, dtype=np.float64).ravel()

    if x.size != y.size:
        raise ValueError(f"activity has {x.size} entries, detected has {y.size}")

    result = {
        "n": int(x.size),
        "detection_rate": float(y.mean()) if y.size else float("nan"),
        "slope": float("nan"),
        "intercept": float("nan"),
        "converged": False,
        "covariate_slopes": [],
    }
    # With no variation in the outcome the slope is unbounded, and with no
    # variation in activity it is undefined.
    if x.size < 3 or len(np.unique(y)) < 2 or np.ptp(x) == 0:
        return result

    if standardise:
        x = (x - x.mean()) / x.std()

    columns = [np.ones_like(x), x]
    if covariates is not None:
        extra = np.asarray(covariates, dtype=np.float64)
        if extra.ndim == 1:
            extra = extra[:, None]
        if extra.shape[0] != x.size:
            raise ValueError(f"covariates have {extra.shape[0]} rows, "
                             f"activity has {x.size}")
        for index in range(extra.shape[1]):
            column = extra[:, index]
            spread = column.std()
            # A constant covariate adds a column collinear with the
            # intercept, which makes the Hessian singular.
            if spread == 0 or not np.all(np.isfinite(column)):
                continue
            columns.append((column - column.mean()) / spread
                           if standardise else column)

    design = np.column_stack(columns)
    # Each column needs data behind it, or the fit is unidentified rather
    # than merely imprecise.
    if x.size <= design.shape[1]:
        return result
    beta = np.zeros(design.shape[1], dtype=np.float64)

    for _ in range(100):
        eta = design @ beta
        # expit rather than 1/(1+exp(-eta)): the explicit form overflows for
        # the large |eta| that separable data drives the fit towards.
        probability = expit(eta)
        weights = np.clip(probability * (1.0 - probability), 1e-10, None)
        gradient = design.T @ (y - probability)
        hessian = design.T @ (design * weights[:, None])
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return result
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            result["converged"] = True
            break

    result["intercept"] = float(beta[0])
    result["slope"] = float(beta[1])
    result["covariate_slopes"] = [float(value) for value in beta[2:]]
    return result
