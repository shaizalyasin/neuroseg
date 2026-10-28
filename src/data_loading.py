from pathlib import Path
import json

import imageio
import imageio.v3 as iio
import numpy as np
import tifffile


def load_video(path: str) -> np.ndarray:
    """Load an AVI video file into a (T, H, W) NumPy array.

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
        # Convert RGB → grayscale
        if frame.ndim == 3:
            frame = np.mean(frame, axis=-1)
        frames.append(frame)
    reader.close()

    if len(frames) == 0:
        raise ValueError(f"No frames read from {path}")

    stack = np.array(frames, dtype=np.float32)
    return stack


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


def load_czi(path: str) -> np.ndarray:
    """Load a CZI or .sec file into a (T, H, W) NumPy array.

    Handles multi channel, and other extra dimensions by
    taking the first element along those axes.

    Parameters
    path : str
        Path to the CZI or .sec file.

    Returns
    np.ndarray
        Float32 array of shape (T, H, W).
    """
    from aicspylibczi import CziFile

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CZI file not found: {path}")

    czi = CziFile(str(path))
    dims = czi.get_dims_shape()
    print(f"  CZI dimensions: {dims}")

    data, dim_order = czi.read_image()
    # dim_order is list of tuples like [('T', 764), ('Y', 512), ('X', 248), ('C', 1), ('Z', 1)]
    axes = [d[0] for d in dim_order]
    print(f"  Raw shape: {data.shape}, axes: {axes}")

    # We want to keep only T, Y, X. For all other axes, take index 0.
    target_axes = ['T', 'Y', 'X']
    keep_indices = []
    for ax in target_axes:
        if ax in axes:
            keep_indices.append(axes.index(ax))
        else:
            raise ValueError(f"CZI missing required axis '{ax}'. Found axes: {axes}")

    # Reduce extra axes (all except T,Y,X) by taking first element
    reduce_axes = [i for i, ax in enumerate(axes) if ax not in target_axes]
    for idx in sorted(reduce_axes, reverse=True):
        data = np.take(data, 0, axis=idx)
        axes.pop(idx)

    # Now axes should be exactly ['T','Y','X'] in some order. Permute to T,Y,X.
    if axes != target_axes:
        perm = [axes.index(ax) for ax in target_axes]
        data = np.transpose(data, perm)

    data = data.astype(np.float32)
    print(f"  Extracted: {data.shape[0]} frames, {data.shape[1]}x{data.shape[2]} px")
    return data


def load_data(path: str) -> np.ndarray:
    """Detect file format and load into a NumPy array.

    Supported formats: .avi, .tif/.tiff, .czi, .sec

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
    elif suffix in (".tif", ".tiff"):
        return load_tif(path)
    elif suffix in (".czi", ".sec"):
        return load_czi(path)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. "
            "Supported formats: .avi, .tif, .tiff, .czi, .sec"
        )


def extract_fps(path: str) -> float:
    """Extract frame rate from file metadata.
    
    Returns
    float or None
        The detected frame rate in Hz, or None if not found.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in (".tif", ".tiff"):
        try:
            with tifffile.TiffFile(str(path)) as tif:
                if tif.imagej_metadata:
                    md = tif.imagej_metadata
                    if 'finterval' in md and md['finterval'] > 0:
                        return 1.0 / md['finterval']
                    elif 'fps' in md:
                        return float(md['fps'])
        except Exception:
            pass

    elif suffix == ".avi":
        try:
            import imageio
            reader = imageio.get_reader(str(path))
            meta = reader.get_meta_data()
            reader.close()
            if 'fps' in meta and meta['fps'] > 0:
                return float(meta['fps'])
        except Exception:
            pass
    
    return None


def load_neurofinder(folder_path: str, max_frames: int = None):
    folder  = Path(folder_path)
    img_dir = folder / "images"

    if not img_dir.exists():
        raise FileNotFoundError(f"Not found: {img_dir}")

    img_files = sorted(img_dir.glob("*.tiff"))
    if max_frames is not None:
        img_files = img_files[:max_frames]

    print(f"  Loading {len(img_files)} frames...")

    # Read all frames in one tifffile call per file — still individual
    # but faster than imageio
    stack = np.array(
        [tifffile.imread(str(f)) for f in img_files],
        dtype=np.float32
    )
    print(f"  Stack: {stack.shape}")

    # Load ground truth
    regions_file = folder / "regions" / "regions.json"
    regions_data = []
    if regions_file.exists():
        with open(regions_file) as f:
            regions_data = json.load(f)

    _, h, w = stack.shape

    # Return label image not binary mask — needed for compute_f1
    gt_labels = np.zeros((h, w), dtype=np.int32)
    for i, r in enumerate(regions_data, start=1):
        for y, x in r.get("coordinates", []):
            if 0 <= y < h and 0 <= x < w:
                gt_labels[y, x] = i

    print(f"  GT neurons: {gt_labels.max()}")
    return stack, gt_labels


def load_mendeley_nls(tif_path: str, channel: int = 0) -> np.ndarray:
    """Load interlaced Mendeley NLS-GCaMP data.
    
    Parameters
    ----------
    tif_path : str
        Path to the TIF file.
    channel : int, default 0
        Channel to extract (0 = green GCaMP, 1 = red LED marker).
        
    Returns
    -------
    np.ndarray
        Float32 array of shape (T, H, W).
    """
    path = Path(tif_path)
    if not path.exists():
        raise FileNotFoundError(f"TIF file not found: {path}")
        
    data = tifffile.imread(str(path))
    
    # Check if data is (T, C, H, W)
    if data.ndim == 4 and data.shape[1] == 2:
        stack = data[:, channel, :, :]
    # Or if data was read as flat interlaced (T*C, H, W)
    elif data.ndim == 3 and data.shape[0] % 2 == 0:
        data = data.reshape(-1, 2, data.shape[1], data.shape[2])
        stack = data[:, channel, :, :]
    else:
        raise ValueError(f"Expected shape (T, 2, H, W) or interlaced (T*2, H, W), got {data.shape}")
        
    return stack.astype(np.float32)


def load_huge_tiff(tiff_path: str, max_frames: int = 500) -> np.ndarray:
    """Load a large TIFF file using memory mapping.
    
    Designed for very large files (>1 GB) to avoid loading everything into RAM.
    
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
        
    # Memory-map the file
    memmap_data = tifffile.memmap(str(path))
    
    num_frames = min(max_frames, memmap_data.shape[0])
    stack = memmap_data[:num_frames].copy().astype(np.float32)
    print(f"Loaded {num_frames} frames from huge TIFF")
    
    return stack

def summarise(data: np.ndarray, name: str = "") -> None:
    """Print a summary of a loaded array (shape, dtype, value range)."""
    header = f"- {name} -" if name else "- summary -"
    print(header)
    print(f"  shape : {data.shape}")
    print(f"  dtype : {data.dtype}")
    print(f"  min   : {data.min():.4f}")
    print(f"  max   : {data.max():.4f}")
    p1, p99 = np.percentile(data, [1, 99])
    print(f"  p1    : {p1:.4f}")
    print(f"  p99   : {p99:.4f}")
    