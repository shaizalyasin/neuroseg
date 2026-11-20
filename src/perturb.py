"""Controlled changes to the input movie, shared by both halves of H2.

Every other hypothesis in this project is observational: 19 recordings are
measured as they come and relationships are read across them. That design is
what the annotation-protocol confound keeps threatening, because lab, label
protocol, firing rate and optics all vary together and no single recording can
be compared with itself.

These functions exist so H2 does not work that way. They change the movie and
leave every detection stage untouched, so each recording is compared with
itself and the only thing that differs is the input. Motion degrades it;
denoising improves it. The same harness carries both.

Motion is generated in two components, because they are not the same
perturbation and the pipeline's own summary already separates them:

- `jitter` moves the field frame to frame. A pixel's time series stops being
  one neuron's, which is what the correlation map reads.
- `drift` moves it slowly from one end of the recording to the other. Each
  pixel still sees one neuron for a long run, so local correlation survives,
  but a time projection smears, which is what Cellpose reads.

So the two components are expected to damage different evidence sources, and
are therefore injected independently rather than as one amplitude. Both are
specified in the units `scripts/measure_motion.py` reports, so a sweep can say
where it sits against the real recordings instead of using arbitrary numbers.
"""
import numpy as np
from scipy.ndimage import shift as ndshift
from tqdm import tqdm

# Must match scripts.measure_motion, which defines what `drift_px` means.
# Imported there rather than here to keep this module free of script imports.
EDGE_FRACTION = 0.1

MOTION_KINDS = ("jitter", "drift", "both", "constant", "roundtrip")


def _measured_jitter(shifts: np.ndarray) -> float:
    """Median frame-to-frame step, as `summarise_motion` computes it."""
    steps = np.linalg.norm(np.diff(shifts, axis=0), axis=1)
    return float(np.median(steps)) if steps.size else 0.0


def _measured_drift(shifts: np.ndarray) -> float:
    """Net end-to-end movement, as `summarise_motion` computes it."""
    edge = max(1, int(len(shifts) * EDGE_FRACTION))
    return float(np.linalg.norm(shifts[-edge:].mean(axis=0)
                                - shifts[:edge].mean(axis=0)))


def _scaled_to(component: np.ndarray, target: float, measure) -> np.ndarray:
    """Rescale a displacement component so `measure` returns `target`.

    The two components are calibrated numerically against the same functions
    that measure real recordings, rather than from the algebra of the
    distribution they are drawn from. That way the generator cannot drift out
    of step with the measurement: if `summarise_motion` changes what it means
    by jitter or drift, these follow it.
    """
    if target <= 0:
        return np.zeros_like(component)
    actual = measure(component)
    if actual <= 0:
        return np.zeros_like(component)
    return component * (target / actual)


def synthetic_shifts(n_frames: int, jitter_px: float = 0.0,
                     drift_px: float = 0.0, kind: str = "both",
                     seed: int = 0) -> np.ndarray:
    """Displacements to add to a recording, in pixels.

    Parameters
    ----------
    n_frames : int
        Length of the recording the shifts are for.
    jitter_px : float
        Target median frame-to-frame step. Drawn as independent per-frame
        offsets, not a random walk, so the field stays centred and `drift_px`
        remains the only source of net movement.
    drift_px : float
        Target net movement between the first and last tenth of the
        recording, along one randomly chosen direction.
    kind : str
        'jitter' or 'drift' injects one component alone, which is how the two
        are told apart. 'both' injects them together.

        The remaining two are controls for the resampling that injection and
        correction each perform, rather than kinds of motion. 'constant'
        displaces every frame by the same `drift_px` offset, so there is no
        relative motion to correct. 'roundtrip' returns the same ramp as
        'drift', to be applied forwards and then backwards by
        `apply_roundtrip`.

        'constant' is only interpretable below the centroid matching radius.
        Correction registers each frame to the stack's own mean, which a
        constant offset displaces identically, so the offset survives
        correction untouched and the detections sit that far from the ground
        truth. Once the offset exceeds the matching radius, nothing matches
        and the arm reports the radius rather than the blur. 'roundtrip' has
        no such ceiling: it resamples twice with the real subpixel phases of
        the drift arm and lands back on the original coordinates.
    seed : int
        Fixes the draw. Needed for real error bars here, unlike elsewhere in
        the pipeline: this is the one stage with a random component.

    Returns
    -------
    np.ndarray
        (T, 2) array of (dy, dx) displacements, float64.
    """
    if kind not in MOTION_KINDS:
        raise ValueError(f"Unknown motion kind {kind!r}; "
                         f"expected one of {MOTION_KINDS}")
    if n_frames <= 0:
        raise ValueError(f"Need at least one frame, got {n_frames}")
    if jitter_px < 0 or drift_px < 0:
        raise ValueError("Displacements are magnitudes and cannot be negative")

    rng = np.random.default_rng(seed)
    direction = rng.normal(size=2)
    norm = np.linalg.norm(direction)
    direction = (direction / norm if norm > 0
                 else np.array([1.0, 0.0]))

    if kind == "constant":
        return np.tile(direction * drift_px, (n_frames, 1))

    shifts = np.zeros((n_frames, 2), dtype=np.float64)

    if kind in ("jitter", "both", "roundtrip") and jitter_px > 0:
        offsets = rng.normal(size=(n_frames, 2))
        # A single frame has no step to measure, so jitter is undefined for it
        # and the component stays zero rather than being scaled by nothing.
        shifts += _scaled_to(offsets, jitter_px, _measured_jitter)

    if kind in ("drift", "both", "roundtrip") and drift_px > 0:
        ramp = np.linspace(0.0, 1.0, n_frames)[:, None] * direction
        shifts += _scaled_to(ramp, drift_px, _measured_drift)

    return shifts


def apply_shifts(stack: np.ndarray, shifts: np.ndarray,
                 in_place: bool = False) -> np.ndarray:
    """Displace each frame of a stack by the matching row of `shifts`.

    Uses the same resampling call as `motion_correct`, so injection and
    correction are the same operator and a sweep is not measuring a difference
    between two interpolation schemes. An all-zero `shifts` is returned
    untouched rather than resampled, which keeps the zero point of a sweep
    exactly equal to the unperturbed run; the 'constant' kind is there to
    measure what resampling alone costs.

    Parameters
    ----------
    stack : np.ndarray
        (T, H, W) array.
    shifts : np.ndarray
        (T, 2) displacements in pixels.
    in_place : bool
        Write shifted frames back into `stack` instead of allocating a second
        one, which at full length saves several GB. Each frame is resampled
        into a temporary first, so a frame is never read after being written.

    Returns
    -------
    np.ndarray
        The displaced stack, (T, H, W).
    """
    if stack.ndim != 3:
        raise ValueError(f"Need a (T, H, W) stack, got {stack.shape}")
    if shifts.shape != (stack.shape[0], 2):
        raise ValueError(f"Need one (dy, dx) per frame: expected "
                         f"{(stack.shape[0], 2)}, got {shifts.shape}")

    if not np.any(shifts):
        return stack

    out = stack if in_place else np.empty_like(stack)
    for i in tqdm(range(stack.shape[0]), desc="Injecting motion"):
        out[i] = ndshift(stack[i], shifts[i], mode="nearest")
    return out


def apply_roundtrip(stack: np.ndarray, shifts: np.ndarray,
                    in_place: bool = False) -> np.ndarray:
    """Resample twice with the given displacements and no net movement.

    This is the control the `constant` kind cannot be above the centroid
    matching radius. A real motion arm resamples each frame twice -- once
    injecting, once correcting -- and that alone costs the detectors
    something: on 02.00 at 16 px it costs the correlation map 30% of its
    recall while leaving Cellpose untouched. Measuring that needs a stack
    put through the same two resamplings with the same subpixel phases but
    with no motion left in it, and that is what applying `shifts` and then
    `-shifts` gives: the frames return to the original coordinates, so the
    ground truth still describes them, at any amplitude.

    Pass it the displacement of the arm it is pricing. Jitter and drift are
    uncorrelated at the same seed, so a drift round trip is not a control
    for the jitter arm.
    """
    moved = apply_shifts(stack, shifts, in_place=in_place)
    return apply_shifts(moved, -shifts, in_place=in_place)


def recovery_fraction(injected: np.ndarray, residual: np.ndarray) -> float:
    """How much of the injected displacement motion correction removed.

    Without this a degradation curve says only that scores fell. With it the
    curve can be read: whether correction held and the detectors still
    suffered, or whether correction broke down and took both with it. The
    figure is the drop in root-mean-square displacement, so 1.0 is perfect
    recovery and 0.0 is none.

    Parameters
    ----------
    injected : np.ndarray
        (T, 2) displacements that were added.
    residual : np.ndarray
        (T, 2) displacements measured after correction, from
        `frame_displacements`.
    """
    if injected.shape != residual.shape:
        raise ValueError(f"Shape mismatch: {injected.shape} vs "
                         f"{residual.shape}")
    before = float(np.sqrt((injected ** 2).sum(axis=1).mean()))
    if before <= 0:
        return float("nan")
    after = float(np.sqrt((residual ** 2).sum(axis=1).mean()))
    return 1.0 - after / before
