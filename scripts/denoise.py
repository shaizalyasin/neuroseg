"""Denoise one recording with DeepCAD-RT, for H2a.

H2a asks whether strengthening temporal evidence helps the temporal detector
while leaving the morphological one alone. The denoiser is self-supervised --
it trains on the recording itself and uses no labels -- so nothing about the
ground truth enters here.

This runs in the denoiser's own virtualenv, never in the pipeline's. The two
never share a process: this writes a movie to disk and `main.py --movie`
reads it back. That is what keeps every detection stage byte-identical
between the raw and denoised arms, which is the only reason the comparison
means anything.

    python scripts/denoise.py --series 02.00

Denoising happens on the RAW movie, before motion correction, so the denoised
arm goes through exactly the same pipeline as the raw one. The alternative --
denoising the motion-corrected stack -- would either resample the frames
twice or require the two arms to be corrected differently, and motion in
these recordings is low enough (median frame-to-frame step under 1 px) that
the denoiser is not fighting it.

Two things about the library shape this script. Its classes take a single
parameter dictionary and write into timestamped, nested directories whose
names are built at runtime, so what they produced has to be discovered
afterwards rather than predicted. And its training and inference stages
communicate through those directories, so the model folder is discovered the
same way.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import neurofinder_path, output_root
from src.data_loading import load_neurofinder

PATCH = 150
TRAIN_OVERLAP = 0.25
# The library's own demo uses a larger overlap at inference than in training,
# which reduces seam artefacts where patches meet.
TEST_OVERLAP = 0.6
EPOCHS = 10
FMAP = 16


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a self-supervised denoiser on one recording and "
                    "write the denoised movie for main.py --movie")
    parser.add_argument("--series", default="02.00")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Development only. A short movie gives the "
                             "denoiser less to learn from and the comparison "
                             "a different recording length, so a real run "
                             "caps nothing")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patch", type=int, default=PATCH)
    parser.add_argument("--train-size", type=int, default=6000,
                        help="Patches drawn per epoch")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root", default=None,
                        help="Working directory for the denoiser's own "
                             "files (default: <output root>/denoise)")
    parser.add_argument("--keep-intermediate", action="store_true",
                        help="Keep the input copy and the library's nested "
                             "output tree instead of removing them. They are "
                             "several GB per recording")
    parser.add_argument("--model", default=None,
                        help="Skip training and run inference with this "
                             "model folder under <root>/<series>/pth, named "
                             "or given as a path. Training saves weights "
                             "every epoch and inference is a separate stage, "
                             "so a run whose training finished and whose "
                             "inference died has everything it needs on "
                             "disk; retraining would buy nothing and cost "
                             "hours")
    return parser.parse_args()


def as_input_dtype(stack):
    """Back to the dtype the recording was stored in.

    `load_neurofinder` returns float32 for the pipeline's benefit, but these
    are 16-bit microscope frames and the denoiser writes its output in
    whatever dtype it was given. Handing it float32 would quadruple every
    intermediate file for no added information.
    """
    finite = stack[np.isfinite(stack)]
    if finite.size and (finite.min() < 0 or finite.max() > 65535):
        raise ValueError(
            f"Values outside the 16-bit range ({finite.min():.1f} to "
            f"{finite.max():.1f}); refusing to write a movie that would be "
            "clipped before the denoiser ever sees it.")
    return np.rint(stack).astype(np.uint16)


def newest_directory(parent, before=None):
    """The directory the library just created under `parent`.

    Its folder names carry a timestamp built at runtime, so the only way to
    name what a stage produced is to look. `before` is the set of entries
    that existed beforehand, which turns "newest" into "new" and makes a
    second run on the same tree unambiguous.
    """
    parent = Path(parent)
    if not parent.is_dir():
        return None
    entries = {path for path in parent.iterdir() if path.is_dir()}
    if before is not None:
        entries -= set(before)
    if not entries:
        return None
    return max(entries, key=lambda path: path.stat().st_mtime)


def find_denoised(output_dir):
    """The single denoised stack under the library's nested output tree."""
    matches = sorted(Path(output_dir).rglob("*_output.tif"))
    if not matches:
        return None
    if len(matches) > 1:
        # One input stack should give one output. More means a previous run
        # was left behind, and picking by time would be a guess.
        raise RuntimeError(
            f"{len(matches)} denoised stacks under {output_dir}; expected "
            f"one. Remove the old output tree and run again:\n  "
            + "\n  ".join(str(path) for path in matches[:5]))
    return matches[0]


def existing_input(directory, shape):
    """Whether the input copy is already there and describes this recording.

    Only consulted when training is being skipped, where the copy was
    written by the run that trained the model. The shape comes from the TIFF
    header rather than the frames, so this stays cheap on a 4 GB file. A
    truncated or unreadable file counts as absent and gets rewritten.
    """
    target = Path(directory) / "movie.tif"
    if not target.is_file():
        return False
    try:
        with tifffile.TiffFile(target) as handle:
            found = tuple(handle.series[0].shape)
    except Exception:
        return False
    return found == tuple(shape)


def model_folder(name, pth_dir):
    """The saved model to run inference with, named or given as a path."""
    folder = Path(name)
    if not folder.is_absolute():
        folder = pth_dir / name
    if not folder.is_dir():
        raise ValueError(
            f"No model folder at {folder}. Training writes one per run under "
            f"{pth_dir}; list it to see what is there.")
    weights = sorted(folder.glob("*.pth"))
    if not weights:
        raise ValueError(
            f"{folder} holds no .pth file, so there is nothing to run "
            "inference with. Training did not reach the end of an epoch.")
    return folder, weights


def write_input(stack, directory):
    """One multi-page TIFF in a folder of its own, which is what it reads."""
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    target = directory / "movie.tif"
    write_stack(target, as_input_dtype(stack))
    return target


def write_stack(path, stack):
    """Write (T, H, W) as one page per frame.

    `photometric` is given explicitly because tifffile reads a leading axis
    of 3 or 4 as colour channels and stores the stack as RGB component
    planes. A movie that short only turns up in a smoke test, but a stack
    tagged as colour can be read back with its axes permuted, and the frames
    would then be scored against the wrong ground truth without anything
    failing.
    """
    tifffile.imwrite(path, stack, photometric="minisblack")


def train(args, datasets_path, pth_dir):
    from deepcad.train_collection import training_class

    existing = [path for path in Path(pth_dir).iterdir()
                if path.is_dir()] if Path(pth_dir).is_dir() else []
    training_class({
        "patch_x": args.patch, "patch_y": args.patch, "patch_t": args.patch,
        "overlap_factor": TRAIN_OVERLAP,
        "scale_factor": 1,
        "select_img_num": 100000,
        "train_datasets_size": args.train_size,
        "datasets_path": str(datasets_path),
        "pth_dir": str(pth_dir),
        "n_epochs": args.epochs,
        "lr": 0.00005, "b1": 0.5, "b2": 0.999,
        "fmap": FMAP,
        "GPU": args.gpu,
        "num_workers": args.workers,
        # Both write PNGs per epoch and neither is read by anything here.
        "visualize_images_per_epoch": False,
        "save_test_images_per_epoch": False,
    }).run()

    model = newest_directory(pth_dir, before=existing)
    if model is None:
        raise RuntimeError(
            f"Training left no model folder under {pth_dir}. It reported "
            "success, so look at its output above before rerunning.")
    return model


def denoise(args, datasets_path, pth_dir, model_dir, output_dir):
    from deepcad.test_collection import testing_class

    testing_class({
        "patch_x": args.patch, "patch_y": args.patch, "patch_t": args.patch,
        "overlap_factor": TEST_OVERLAP,
        "scale_factor": 1,
        "test_datasize": 100000,
        "datasets_path": str(datasets_path),
        "pth_dir": str(pth_dir),
        "denoise_model": model_dir.name,
        "output_dir": str(output_dir),
        "fmap": FMAP,
        "GPU": args.gpu,
        "num_workers": args.workers,
        "visualize_images_per_epoch": False,
    }).run()

    produced = find_denoised(output_dir)
    if produced is None:
        raise RuntimeError(
            f"Inference left no *_output.tif under {output_dir}.")
    return produced


def main():
    args = parse_args()

    root = Path(args.root) if args.root else output_root() / "denoise"
    series_root = root / args.series
    datasets_path = series_root / "input"
    pth_dir = series_root / "pth"
    output_dir = series_root / "results"
    for directory in (pth_dir, output_dir):
        directory.mkdir(parents=True, exist_ok=True)

    started = time.time()
    print(f"Loading {args.series}")
    stack, _, info = load_neurofinder(args.series, max_frames=args.max_frames)
    shape = stack.shape
    print(f"  {shape[0]} frames of {shape[1]}x{shape[2]}")

    if min(shape[1], shape[2]) < args.patch:
        raise ValueError(
            f"Patch size {args.patch} exceeds the frame ({shape[1]}x"
            f"{shape[2]}). Pass a smaller --patch.")
    if shape[0] < args.patch:
        raise ValueError(
            f"Patch depth {args.patch} exceeds the recording's {shape[0]} "
            "frames. Pass a smaller --patch, or drop --max-frames.")

    if args.model:
        model_dir, weights = model_folder(args.model, pth_dir)
        if existing_input(datasets_path, shape):
            print(f"Reusing the input copy at {datasets_path}")
        else:
            print(f"Writing input copy to {datasets_path}")
            write_input(stack, datasets_path)
        del stack
        print(f"\nSkipping training: {len(weights)} saved epoch(s) in "
              f"{model_dir.name}")
        print(f"  using {weights[-1].name}, which is the one the library "
              "picks")
    else:
        print(f"Writing input copy to {datasets_path}")
        write_input(stack, datasets_path)
        del stack

        print(f"\nTraining for {args.epochs} epoch(s)")
        model_dir = train(args, datasets_path, pth_dir)
        print(f"  model: {model_dir}")

    print("\nDenoising")
    produced = denoise(args, datasets_path, pth_dir, model_dir, output_dir)
    print(f"  produced: {produced}")

    denoised = tifffile.imread(produced)
    if denoised.shape != shape:
        raise RuntimeError(
            f"Denoised stack is {denoised.shape} but the recording is "
            f"{shape}. The ground truth describes the original field, so a "
            "different shape cannot be scored against it.")

    target = root / f"denoised_{args.series}.tif"
    write_stack(target, denoised)
    print(f"\nDenoised movie: {target}")
    print(f"  dtype {denoised.dtype}, "
          f"mean {float(denoised.mean()):.1f} against the raw recording's")

    if not args.keep_intermediate:
        for directory in (datasets_path, output_dir):
            shutil.rmtree(directory, ignore_errors=True)
        print("  removed the input copy and the nested output tree")

    print(f"\nTook {(time.time() - started) / 60:.1f} min")
    print(f"\nNext, on the pipeline side:\n"
          f"  python main.py --series {args.series} --movie {target} \\\n"
          f"      --method both --fusion all --gpu --hypothesis h2a")
    return 0


if __name__ == "__main__":
    sys.exit(main())
