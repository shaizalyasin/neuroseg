"""Experiment logging.

One row per run, keyed by a UID, plus a per-run config that reproduces it.

The UID replaces the old max-plus-one counter, which read experiments.csv to
pick the next number. Under the H2 motion sweep ("submit as many short jobs")
concurrent jobs would read the same value and write colliding run_ids.

Per-run JSON files are the source of truth and each job writes only its own,
so there is no contention. experiments.csv is derived from them by
`rebuild_experiments_csv`, which is safe to run at any time and is the thing
to open when looking at results.
"""
import csv
import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from src.config import experiments_root, output_root

CONFIGS_DIRNAME = "configs"
METRICS_DIRNAME = "metrics"
EXPERIMENTS_CSV = "experiments.csv"

# Canonical column order. Keys present in runs but missing here are appended,
# sorted, so adding a metric never silently drops it from the CSV.
CSV_COLUMNS = [
    "uid", "timestamp", "hypothesis", "condition", "method",
    "dataset", "lab", "split", "seed",
    "n_frames_loaded", "n_frames_total", "rate_hz",
    "motion_correct", "background_stage", "dff_baseline", "dff_window_seconds",
    "perturbation", "motion_jitter_px", "motion_drift_px", "motion_kind",
    "motion_seed", "motion_recovery", "movie_source",
    "projection", "corr_threshold", "corr_threshold_mode",
    "corr_min_area", "corr_max_area",
    "cp_model", "cp_diameter", "fuse_score_weight",
    "n_gt", "n_pred",
    "precision_centroid", "recall_centroid", "f1_centroid",
    "inclusion", "exclusion",
    "precision_iou50", "recall_iou50", "f1_iou50",
    "precision_iou30", "recall_iou30", "f1_iou30",
    "mean_snr", "std_snr",
    "runtime_s", "git_commit", "slurm_job_id", "notes",
]

# Keys that belong in the per-run config/metrics files but not in a CSV cell.
_NON_SCALAR_KEYS = ("matches_centroid",)


def new_uid() -> str:
    """Collision-free run identifier, safe from concurrent SLURM jobs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    job = os.environ.get("SLURM_JOB_ID")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    suffix = uuid.uuid4().hex[:6]
    parts = [stamp]
    if job:
        parts.append(f"j{job}")
    if task:
        parts.append(f"t{task}")
    parts.append(suffix)
    return "-".join(parts)


def git_commit() -> str:
    """Current commit, so a logged result can be traced to the code."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
            cwd=Path(__file__).resolve().parent.parent,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def configs_dir() -> Path:
    """Per-run configuration files, one per UID, tracked in git."""
    path = experiments_root() / CONFIGS_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def metrics_dir() -> Path:
    """Per-run metrics, one per UID, tracked in git.

    These are the source of truth for experiments.csv, and each job writes
    only its own file, so concurrent array tasks cannot collide.
    """
    path = experiments_root() / METRICS_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def snr_summary(snr_values) -> dict:
    """Mean and standard deviation of per-neuron SNR, NaN-safe."""
    values = np.asarray(snr_values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean_snr": "", "std_snr": ""}
    return {"mean_snr": float(values.mean()), "std_snr": float(values.std())}


def log_run(uid: str, config: dict, metrics: dict,
            rebuild_csv: bool = None) -> Path:
    """Write one run's config and metrics, then refresh the CSV.

    Parameters
    ----------
    uid : str
        From `new_uid()`.
    config : dict
        Everything needed to reproduce the run.
    metrics : dict
        Scores and counts. Non-scalar entries (e.g. the per-neuron match list)
        are kept in the JSON but left out of the CSV.
    rebuild_csv : bool, optional
        Whether to regenerate experiments.csv afterwards. Defaults to False
        inside a SLURM array task, where many jobs finish at once and the
        sweep should aggregate once at the end instead.

    Returns
    -------
    Path
        The run's configuration file.
    """
    record = {
        "uid": uid,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        **config,
        **metrics,
    }

    # The config carries its own uid so a file on its own is enough to
    # reproduce the run, without having to find the matching CSV row.
    stored_config = {"uid": uid, **config}

    config_path = configs_dir() / f"config_{uid}.yaml"
    with open(config_path, "w") as f:
        yaml.dump(stored_config, f, default_flow_style=False, sort_keys=False)
    with open(metrics_dir() / f"{uid}.json", "w") as f:
        json.dump(_jsonable(record), f, indent=1, sort_keys=True)

    print(f"  Logged run {uid} -> {config_path}")

    if rebuild_csv is None:
        rebuild_csv = "SLURM_ARRAY_TASK_ID" not in os.environ
    if rebuild_csv:
        rebuild_experiments_csv()

    return config_path


def _jsonable(value):
    """Convert numpy scalars and arrays so json.dump accepts them."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def load_runs() -> list:
    """Every logged run, oldest first."""
    records = []
    for metrics_file in sorted(metrics_dir().glob("*.json")):
        try:
            with open(metrics_file) as f:
                records.append(json.load(f))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  Warning: skipping unreadable {metrics_file}: {exc}")
    records.sort(key=lambda r: r.get("timestamp", ""))
    return records


def rebuild_experiments_csv(path: Path = None) -> Path:
    """Regenerate experiments.csv from the per-run JSON files.

    Derived and idempotent: safe to delete and safe to run while jobs are
    still writing their own run directories.
    """
    records = load_runs()
    target = Path(path) if path else experiments_root() / EXPERIMENTS_CSV
    target.parent.mkdir(parents=True, exist_ok=True)

    extra = sorted({
        key for record in records for key in record
        if key not in CSV_COLUMNS and key not in _NON_SCALAR_KEYS
    })
    columns = CSV_COLUMNS + extra

    with open(target, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({
                key: _format(record.get(key, "")) for key in columns
            })

    print(f"  experiments.csv rebuilt: {len(records)} runs -> {target}")
    return target


def _format(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, bool):
        return str(value)
    if value is None:
        return ""
    return value
