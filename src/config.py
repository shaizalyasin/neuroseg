"""Path configuration.

The data root differs between the cluster and local development, so nothing
here may be hardcoded at a call site. Set NEUROSEG_DATA and NEUROSEG_OUTPUT;
both fall back to directories under the repo for local work.

On the cluster:
    export NEUROSEG_DATA=$WORK/neuroseg/data
    export NEUROSEG_OUTPUT=$WORK/neuroseg/output
"""
import os
from pathlib import Path

ENV_DATA = "NEUROSEG_DATA"
ENV_OUTPUT = "NEUROSEG_OUTPUT"

_REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """Root directory holding the downloaded datasets."""
    value = os.environ.get(ENV_DATA)
    return Path(value) if value else _REPO_ROOT / "data"


def output_root() -> Path:
    """Root directory for bulk artefacts: figures, anything large.

    Lives outside git, on $WORK when running on the cluster.
    """
    value = os.environ.get(ENV_OUTPUT)
    return Path(value) if value else _REPO_ROOT / "results"


def experiments_root() -> Path:
    """Directory holding the experiment log, inside the repository.

    The log is a deliverable, not an artefact: the experiment table and the
    per-run configuration that reproduces each row have to be visible to
    anyone who clones the repository. Only small text files go here, so it
    stays in git; figures and traces go to `output_root` instead.

    Deliberately not configurable by environment variable. Pointing it at
    $WORK would put the log back outside the repository, which is the exact
    problem this exists to avoid.
    """
    return _REPO_ROOT / "experiments"


def neurofinder_path(series: str) -> Path:
    """Resolve a Neurofinder series name to its directory.

    Accepts '02.00' or 'neurofinder.02.00'. Tolerates the doubled nesting
    produced by unzipping (neurofinder.02.00/neurofinder.02.00/) as well as
    the flat layout on the cluster.

    Raises
    ------
    FileNotFoundError
        If no candidate directory contains an 'images' subdirectory.
    """
    name = series if series.startswith("neurofinder.") else f"neurofinder.{series}"
    root = data_root()

    candidates = [
        root / name,
        root / name / name,
        root / series,
    ]
    for candidate in candidates:
        if (candidate / "images").is_dir():
            return candidate

    raise FileNotFoundError(
        f"No Neurofinder series '{series}' under {root}. "
        f"Tried: {', '.join(str(c) for c in candidates)}. "
        f"Set {ENV_DATA} if the data lives elsewhere."
    )
