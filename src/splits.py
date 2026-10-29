"""Lab-level splits.

Series number is not lab: 00.xx and 02.xx are both Svoboda. Same lab means
same prep and same optics, so a Svoboda-to-Svoboda split flatters the
result. Splits therefore key on lab, never on series or recording.

The table below is the documented mapping. `lab_of` prefers the lab recorded
in a series' own info.json and falls back to the table when the data is not
present locally; `verify_lab_table` checks the two agree and should be run on
the cluster, where all 19 sets exist.
"""
from src.config import data_root, neurofinder_path

LAB_BY_SERIES = {
    **{f"00.{i:02d}": "svoboda" for i in range(12)},
    "01.00": "hausser",
    "01.01": "hausser",
    "02.00": "svoboda",
    "02.01": "svoboda",
    "03.00": "losonczy",
    "04.00": "harvey",
    "04.01": "harvey",
}

TRAIN_LABS = ("svoboda",)
HELDOUT_LABS = ("hausser", "losonczy", "harvey")

# 04.01 runs at 3 Hz against 7-8 Hz elsewhere: a different temporal regime.
# Keep it out of pooled results or treat it as its own condition.
OFF_RATE_SERIES = ("04.01",)

DEV_SERIES = "02.00"


def normalise_lab(lab: str) -> str:
    """'Svoboda Lab' -> 'svoboda'."""
    return lab.lower().replace(" lab", "").replace("lab", "").strip()


def series_name(series: str) -> str:
    """'neurofinder.02.00' or '02.00' -> '02.00'."""
    return series.replace("neurofinder.", "").strip()


def lab_of(series: str) -> str:
    """Lab for a series, from its info.json when available."""
    name = series_name(series)
    try:
        import json
        info_file = neurofinder_path(name) / "info.json"
        if info_file.exists():
            with open(info_file) as f:
                lab = json.load(f).get("lab")
            if lab:
                return normalise_lab(lab)
    except FileNotFoundError:
        pass

    if name not in LAB_BY_SERIES:
        raise KeyError(f"Unknown series '{series}'; not in LAB_BY_SERIES")
    return LAB_BY_SERIES[name]


def available_series() -> list:
    """Labelled series present under the data root, sorted."""
    found = []
    for name in sorted(LAB_BY_SERIES):
        try:
            path = neurofinder_path(name)
        except FileNotFoundError:
            continue
        if (path / "regions" / "regions.json").exists():
            found.append(name)
    return found


def split_by_lab(series_list: list = None,
                 train_labs: tuple = TRAIN_LABS,
                 exclude_off_rate: bool = True) -> dict:
    """Partition series into train and held-out sets by lab.

    Parameters
    ----------
    series_list : list, optional
        Series to partition. Defaults to everything available locally.
    train_labs : tuple
        Labs that form the training split.
    exclude_off_rate : bool
        Drop series whose frame rate differs from the 7-8 Hz majority
        (currently 04.01 at 3 Hz) from both splits.

    Returns
    -------
    dict
        {'train': [...], 'heldout': [...], 'excluded': [...]} of series names.
    """
    if series_list is None:
        series_list = available_series()

    train, heldout, excluded = [], [], []
    for series in series_list:
        name = series_name(series)
        if exclude_off_rate and name in OFF_RATE_SERIES:
            excluded.append(name)
            continue
        if lab_of(name) in train_labs:
            train.append(name)
        else:
            heldout.append(name)

    return {"train": train, "heldout": heldout, "excluded": excluded}


def verify_lab_table() -> dict:
    """Compare the hardcoded table against each available info.json.

    Returns
    -------
    dict
        {series: (table_lab, info_json_lab)} for every disagreement. Empty
        when the table is correct for everything present.
    """
    import json

    mismatches = {}
    for name, table_lab in sorted(LAB_BY_SERIES.items()):
        try:
            info_file = neurofinder_path(name) / "info.json"
        except FileNotFoundError:
            continue
        if not info_file.exists():
            continue
        with open(info_file) as f:
            actual = normalise_lab(json.load(f).get("lab", ""))
        if actual and actual != table_lab:
            mismatches[name] = (table_lab, actual)
    return mismatches


def describe_splits() -> str:
    """Human-readable split summary, for logs and the report."""
    splits = split_by_lab()
    lines = [f"Data root: {data_root()}"]
    for key in ("train", "heldout", "excluded"):
        members = splits[key]
        labelled = ", ".join(f"{s} ({lab_of(s)})" for s in members) or "none"
        lines.append(f"  {key}: {labelled}")
    return "\n".join(lines)
