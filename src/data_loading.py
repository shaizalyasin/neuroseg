"""Loading recordings and their ground truth.

A Neurofinder series is one TIFF per frame plus regions.json and info.json.
The frame rate comes from info.json and is never defaulted: every time-based
preprocessing parameter is specified in seconds, so a guessed rate silently
changes the window each of them uses.
"""
from pathlib import Path
import json

import imageio
import numpy as np
import tifffile
from tqdm import tqdm

from src.config import neurofinder_path
from src.regions import regions_from_json


def load_video(path: str) -> np.ndarray:
    """Load an AVI video file into a (T, H, W) NumPy array.

    Not on the Neurofinder path; kept for raw lab recordings.

    Parameters
    path : str
        Path to the AVI file.

    Returns
    np.ndarray
        Float32 array of shape (T, H, W).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    reader = imageio.get_reader(str(path))
    frames = []
    for frame in reader:
        # Collapse RGB to grayscale.
        if frame.ndim == 3:
            frame = np.mean(frame, axis=-1)
        frames.append(frame)
    reader.close()

    if len(frames) == 0:
        raise ValueError(f"No frames read from {path}")

    return np.array(frames, dtype=np.float32)


def load_tif(path: str) -> np.ndarray:
    """Load a TIF file into a NumPy array.

    Parameters
    path : str
        Path to the TIF/TIFF file.

    Returns
    np.ndarray
        Float32 array, typically shape (T, H, W).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TIF file not found: {path}")

    with tifffile.TiffFile(str(path)) as tiff:
        data = np.stack([page.asarray() for page in tiff.pages])

    return data.astype(np.float32)


def load_data(path: str) -> np.ndarray:
    """Detect file format and load into a NumPy array.

    Supported formats: .avi, .tif/.tiff, .npy

    .npy is here for movies this project writes rather than reads from a
    dataset, such as a denoised stack handed back through --movie.
    A published denoiser writes TIFF; one written here saves an array.

    Parameters
    path : str
        Path to the data file.

    Returns
    np.ndarray
        Float32 array, typically shape (T, H, W).
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".avi":
        return load_video(path)
    if suffix in (".tif", ".tiff"):
        return load_tif(path)
    if suffix == ".npy":
        if not path.exists():
            raise FileNotFoundError(f"Movie file not found: {path}")
        return np.load(path).astype(np.float32)
    raise ValueError(
        f"Unsupported file format '{suffix}'. "
        "Supported formats: .avi, .tif, .tiff, .npy"
    )


def load_neurofinder(series: str, max_frames: int = None):
    """Load a Neurofinder series with its ground truth and metadata.

    Parameters
    ----------
    series : str
        Series name ('02.00'), series directory name
        ('neurofinder.02.00'), or a full path to the series directory.
        Names are resolved against NEUROSEG_DATA.
    max_frames : int, optional
        Load only the first `max_frames` frames. Development only: a short
        movie handicaps the correlation method specifically, since
        correlation quality depends on the number of timepoints. Whatever cap
        is used must be identical across every condition in an experiment.

    Returns
    -------
    stack : np.ndarray
        Float32 array of shape (T, H, W).
    regions : list of np.ndarray
        Ground-truth regions in file order, each (N, 2) of (y, x). Empty list
        when the series has no labels (the *.test sets). Order matters:
        centroid matching is greedy in ground-truth order.
    info : dict
        Parsed info.json. Carries 'rate-hz' (the frame rate, which must never
        be guessed) and 'lab' (which the lab-level splits key on).
    """
    folder = Path(series)
    if not (folder / "images").is_dir():
        folder = neurofinder_path(series)

    img_files = sorted((folder / "images").glob("*.tif*"))
    if not img_files:
        raise FileNotFoundError(f"No TIFF frames in {folder / 'images'}")

    n_total = len(img_files)
    if max_frames is not None:
        img_files = img_files[:max_frames]
    print(f"  Loading {len(img_files)} of {n_total} frames from {folder.name} ...")

    # Read into a preallocated array rather than building a list and
    # converting it. The list would hold every frame in its native dtype
    # alongside the float32 result: ~3.9 GB of extra peak memory on an
    # 8000-frame recording, for no benefit.
    first = tifffile.imread(str(img_files[0]))
    height, width = first.shape
    stack = np.empty((len(img_files), height, width), dtype=np.float32)
    stack[0] = first
    for index, path in enumerate(tqdm(img_files[1:], desc="Reading frames"),
                                 start=1):
        stack[index] = tifffile.imread(str(path))
    print(f"  Stack: {stack.shape}")

    regions_file = folder / "regions" / "regions.json"
    regions = []
    if regions_file.exists():
        with open(regions_file) as f:
            regions = regions_from_json(json.load(f))
        print(f"  GT regions: {len(regions)}")
    else:
        print("  No regions.json - unlabelled series")

    info_file = folder / "info.json"
    info = {}
    if info_file.exists():
        with open(info_file) as f:
            info = json.load(f)
        print(f"  Lab: {info.get('lab', '?')}, rate: {info.get('rate-hz', '?')} Hz")
    else:
        print(f"  Warning: no info.json in {folder}")

    info.setdefault("series", folder.name.replace("neurofinder.", ""))
    info["n_frames_total"] = n_total
    info["n_frames_loaded"] = len(img_files)

    return stack, regions, info


def pixels_per_micron(info: dict) -> float:
    """Spatial scale from a series' info.json.

    Raises rather than defaulting, for the same reason as `frame_rate`: a
    guessed scale silently changes what the area filter means. The recordings
    run from 0.8 to 1.7 pixels per micron, so a filter expressed in pixels
    accepts a four-fold range of physical cell sizes across them.
    """
    scale = info.get("pixels-per-micron")
    if scale is None:
        raise KeyError(
            "info.json has no 'pixels-per-micron'. The spatial scale must not "
            "be guessed: it sets what the ROI area bounds mean in microns."
        )
    return float(scale)


def area_bounds_px(info: dict, min_um2: float, max_um2: float) -> tuple:
    """Physical ROI area bounds, in pixels for this recording's scale.

    Returns
    -------
    tuple
        (min_px, max_px), rounded to whole pixels.
    """
    per_px_um2 = 1.0 / (pixels_per_micron(info) ** 2)
    return (int(round(min_um2 / per_px_um2)),
            int(round(max_um2 / per_px_um2)))


def frame_rate(info: dict) -> float:
    """Frame rate in Hz from a series' info.json.

    Raises rather than defaulting. A silent fallback previously scored the
    8 Hz development set as if it were 6 Hz, which shifts every time-based
    preprocessing parameter.
    """
    rate = info.get("rate-hz")
    if rate is None:
        raise KeyError(
            "info.json has no 'rate-hz'. The frame rate must not be guessed: "
            "it sets the dF/F baseline window. Pass it explicitly instead."
        )
    return float(rate)


def load_huge_tiff(tiff_path: str, max_frames: int = 500) -> np.ndarray:
    """Load a large TIFF file using memory mapping.

    Not on the Neurofinder path; kept for heavy-motion recordings.

    Parameters
    ----------
    tiff_path : str
        Path to the huge TIF file.
    max_frames : int, default 500
        Maximum number of frames to load into memory.

    Returns
    -------
    np.ndarray
        Float32 array of shape (frames, H, W).
    """
    path = Path(tiff_path)
    if not path.exists():
        raise FileNotFoundError(f"TIF file not found: {path}")

    memmap_data = tifffile.memmap(str(path))

    num_frames = min(max_frames, memmap_data.shape[0])
    stack = memmap_data[:num_frames].copy().astype(np.float32)
    print(f"Loaded {num_frames} frames from huge TIFF")

    return stack


STATS_SAMPLE_LIMIT = 20_000_000


def subsample_for_stats(data: np.ndarray,
                        limit: int = STATS_SAMPLE_LIMIT) -> np.ndarray:
    """A strided view of a large stack, for summary statistics only.

    `np.percentile` copies and partitions its input, so taking it over a full
    8000 x 512 x 512 stack allocates another ~8 GB, exactly when the raw and
    dF/F stacks are both already live. Sampling whole frames keeps this a
    view rather than a copy, and tens of millions of values give percentiles
    far more precise than a diagnostic print needs.
    """
    if data.ndim == 0 or data.size <= limit:
        return data

    per_frame = max(1, data.size // data.shape[0])
    keep_frames = max(1, limit // per_frame)
    step = max(1, data.shape[0] // keep_frames)
    return data[::step]


def summarise(data: np.ndarray, name: str = "") -> None:
    """Print a summary of a loaded array (shape, dtype, value range).

    Percentiles come from a subsample; min and max are exact, since those
    reductions stream rather than allocating.
    """
    header = f"- {name} -" if name else "- summary -"
    sample = subsample_for_stats(data)
    print(header)
    print(f"  shape : {data.shape}")
    print(f"  dtype : {data.dtype}")
    print(f"  min   : {data.min():.4f}")
    print(f"  max   : {data.max():.4f}")
    p1, p99 = np.percentile(sample, [1, 99])
    suffix = "" if sample is data else f"  (from {sample.shape[0]} frames)"
    print(f"  p1    : {p1:.4f}")
    print(f"  p99   : {p99:.4f}{suffix}")
