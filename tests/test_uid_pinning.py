"""Tests for pinning a per-neuron table to the run that produced it.

`analyse_neurons.py` used to describe "the newest run for this series". When
two arrays touch one recording at once -- a projection sweep and a motion
sweep both running 02.00 -- newest means whichever finished last, so a job
writes a table describing someone else's run. That is what happened: 02.00's
max-projection table was attributed to a motion-sweep run, and the result was
a missing pair with no error and no warning anywhere.

These cover the pinning, and specifically that an unresolvable name is an
error rather than a quiet fall back to the old behaviour.
"""

import pytest

from scripts.analyse_neurons import group_runs, latest_group, named_group


def record(uid, method, series, timestamp):
    return {"uid": f"{uid}-{method}", "method": method, "dataset": series,
            "timestamp": timestamp, "matches_centroid": [None, 0]}


def two_method_group(uid, series, timestamp):
    return [record(uid, "cellpose", series, timestamp),
            record(uid, "correlation", series, timestamp)]


@pytest.fixture
def racing_groups():
    """A projection run and a motion run on the same recording, the motion
    one finishing later -- the situation that lost 02.00's table."""
    records = (two_method_group("projection-run", "02.00", "2026-11-19T14:30")
               + two_method_group("motion-run", "02.00", "2026-11-19T14:52"))
    return group_runs(records)


class TestNamedGroup:

    def test_pins_the_run_it_is_given(self, racing_groups):
        base, by_method = named_group(racing_groups, "projection-run")
        assert base == "projection-run"
        assert set(by_method) == {"cellpose", "correlation"}

    def test_latest_would_have_picked_the_other_one(self, racing_groups):
        """The bug, demonstrated: this is what the job used to get."""
        base, _ = latest_group(racing_groups, series="02.00")
        assert base == "motion-run"

    def test_a_method_suffix_is_tolerated(self, racing_groups):
        """A uid copied from a log line carries '-cellpose'; treating that as
        a different run would fail for a reason nobody would guess."""
        base, _ = named_group(racing_groups, "projection-run-cellpose")
        assert base == "projection-run"

    def test_trailing_separator_is_tolerated(self, racing_groups):
        assert named_group(racing_groups, "projection-run-")[0] == \
            "projection-run"

    def test_unknown_uid_is_an_error_not_a_fallback(self, racing_groups):
        """Falling back to the newest run would reintroduce exactly the bug
        this exists to prevent, and would do it silently."""
        with pytest.raises(SystemExit, match="No logged run group"):
            named_group(racing_groups, "never-ran")

    def test_single_method_group_is_refused(self):
        groups = group_runs([record("solo", "cellpose", "02.00", "t")])
        with pytest.raises(SystemExit, match="only 1 method"):
            named_group(groups, "solo")

    def test_missing_requested_methods_are_refused(self, racing_groups):
        with pytest.raises(SystemExit, match="not"):
            named_group(racing_groups, "projection-run",
                        methods=["cellpose", "fusion_channels"])

    def test_runs_without_match_lists_are_not_groups(self):
        """group_runs drops them, so pinning one must say so rather than
        produce an empty table."""
        groups = group_runs([{"uid": "x-cellpose", "method": "cellpose",
                              "dataset": "02.00", "matches_centroid": None}])
        with pytest.raises(SystemExit, match="No logged run group"):
            named_group(groups, "x")


class TestUidFileContract:
    """main.py writes the file only after logging, so its presence means the
    run is in the log. A uid handed out for a run that then failed would send
    the next stage looking for something never written."""

    def test_job_scripts_pin_rather_than_guess(self):
        from pathlib import Path
        for name in ("run_all.sh", "run_projection.sh"):
            text = Path("jobs") / name
            content = text.read_text()
            assert "--uid-file" in content, name
            assert "analyse_neurons.py --series" not in content, name

    def test_main_offers_the_flag(self):
        from pathlib import Path
        assert "--uid-file" in Path("main.py").read_text()
