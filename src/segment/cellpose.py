"""Cellpose segmentation: the morphology-only evidence source.

Cellpose 4.x ignores `model_type` with a warning and always loads its single
`cpsam` model, so the old `model_type="cyto3"` argument had no effect — June's
log rows recording `cp_model=cyto3` were in fact `cpsam` runs. The model name
is therefore read back off the loaded model rather than taken from the caller.
"""
import numpy as np

DEFAULT_MODEL = "cpsam"

# Cached per (model, gpu): loading weights takes seconds and the H2 sweep
# calls this hundreds of times per job.
_model_cache = {}


def _get_model(pretrained_model: str, use_gpu: bool):
    """Return a cached CellposeModel, loading it only on first use.

    Cellpose is imported here rather than at module level so that importing
    this module, and therefore main, does not require cellpose and its torch
    dependency. Only the morphology detector actually needs them, so the rest
    of the pipeline and the test suite run without a multi-gigabyte install.
    """
    from cellpose.models import CellposeModel

    key = (pretrained_model, use_gpu)
    if key not in _model_cache:
        print(f"  Cellpose: loading model '{pretrained_model}' "
              f"(gpu={use_gpu}) ...")
        _model_cache[key] = CellposeModel(pretrained_model=pretrained_model,
                                          gpu=use_gpu)
    return _model_cache[key]


def model_name(pretrained_model: str = DEFAULT_MODEL) -> str:
    """Name to record in the experiment log for a given request."""
    return pretrained_model


def segment_cellpose(image: np.ndarray,
                     pretrained_model: str = DEFAULT_MODEL,
                     diameter: float = None,
                     use_gpu: bool = False,
                     flow_threshold: float = 0.4,
                     cellprob_threshold: float = 0.0,
                     channel_axis: int = None,
                     return_probability: bool = False):
    """Segment neurons with Cellpose on a 2D projection.

    Parameters
    ----------
    image : np.ndarray
        2D image (H, W), e.g. a mean or max projection. A multi-channel
        (H, W, C) image is accepted for H1's fusion condition, in which case
        `channel_axis` must say which axis holds the channels.
    pretrained_model : str
        Cellpose model name or path to a trained model.
    diameter : float or None
        Expected neuron diameter in pixels. None lets Cellpose estimate it.
    use_gpu : bool
        Run on GPU when one is available.
    flow_threshold, cellprob_threshold : float
        Cellpose mask thresholds, exposed so they stay fixed and logged
        rather than being left to drift between runs.
    channel_axis : int or None
        Axis holding channels in a multi-channel image.
    return_probability : bool
        Also return the per-pixel cell probability map, for score-level
        fusion with the correlation map.

    Returns
    -------
    np.ndarray or tuple
        Label image (H, W) with 0 = background, 1..N = detected cells. With
        `return_probability`, a (labels, probability) tuple instead.
    """
    model = _get_model(pretrained_model, use_gpu)

    if diameter is None:
        print("  Cellpose: diameter auto-estimated")
    else:
        print(f"  Cellpose: diameter = {diameter}")

    masks, flows, _ = model.eval(
        image,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        channel_axis=channel_axis,
    )

    n_cells = int(masks.max())
    print(f"  Cellpose segmentation: {n_cells} cells detected")

    if return_probability:
        # flows is [flow_rgb, dP, cellprob]; index 2 is the probability map.
        probability = np.asarray(flows[2], dtype=np.float32)
        if probability.shape != masks.shape:
            raise ValueError(
                f"Cell probability shape {probability.shape} does not match "
                f"masks {masks.shape}; the Cellpose return format has changed."
            )
        return masks, probability

    return masks
