"""Tests for main.py's command-line defaults.

These exist because a stale argparse default silently overrode a corrected
function default: `--dff-baseline` still said "global" after the smoothed
baseline became the default in `compute_dff`, so a full pipeline run used the
unsmoothed baseline and produced dF/F values around 1e18. The function default
was right and the tests passed; only the CLI was wrong.
"""

import sys

import pytest

import main
from src.data_preprocessing import BACKGROUND_STAGE


@pytest.fixture
def args(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    return main.parse_args()


class TestDefaults:

    def test_dff_baseline_is_smoothed(self):
        """Must match compute_dff's own default, or the CLI silently wins."""
        import inspect

        from src.data_preprocessing import compute_dff

        monkey = sys.argv
        sys.argv = ["main.py"]
        try:
            cli_default = main.parse_args().dff_baseline
        finally:
            sys.argv = monkey

        function_default = inspect.signature(
            compute_dff).parameters["baseline"].default
        assert cli_default == function_default == "smoothed"

    def test_background_stage_matches_module_constant(self, args):
        assert args.background_stage == BACKGROUND_STAGE == "after_dff"

    def test_projection_is_mean(self, args):
        """'max' would brighten active cells and confound the activity bias."""
        assert args.projection == "mean"

    def test_no_frame_cap_by_default(self, args):
        assert args.max_frames is None

    def test_development_series(self, args):
        assert args.series == "02.00"

    def test_both_methods(self, args):
        assert args.method == "both"

    def test_corr_threshold_default_matches_the_module_constant(self, args):
        """The CLI default must track the chosen percentile.

        The percentile is picked on the training labs by
        scripts/sweep_threshold.py and recorded as QUANTILE_PERCENTILE. If the
        CLI default drifts from it, runs quietly use a threshold nobody chose.
        """
        from src.segment.correlation import QUANTILE_PERCENTILE

        assert args.corr_threshold == f"q{QUANTILE_PERCENTILE:g}"

    def test_corr_threshold_default_is_a_quantile_not_an_absolute_value(self, args):
        """An absolute default cannot transfer between recordings.

        0.15 was the chance level for a ~400 frame recording and a strong
        signal in an 8000 frame one, so one number cannot serve both.
        """
        assert args.corr_threshold.startswith("q")
        float(args.corr_threshold[1:])

    def test_fusion_off_by_default(self, args):
        """Baselines are the default run; fusion is opt-in."""
        assert args.fusion == "none"


class TestChoices:

    def test_baseline_choices_include_old_behaviours(self):
        """Kept so the change can be measured rather than asserted."""
        parser_choices = _choices("--dff-baseline")
        assert set(parser_choices) == {"smoothed", "global", "sliding"}

    def test_background_stage_choices(self):
        assert set(_choices("--background-stage")) == {
            "after_dff", "before_dff", "none"}

    def test_fusion_choices(self):
        assert set(_choices("--fusion")) == {
            "none", "decision", "channels", "score", "all"}


def _choices(flag):
    monkey = sys.argv
    sys.argv = ["main.py"]
    try:
        parser = _build_parser()
    finally:
        sys.argv = monkey
    for action in parser._actions:
        if flag in action.option_strings:
            return action.choices
    raise AssertionError(f"{flag} not found")


def _build_parser():
    """Rebuild the parser without running main()."""
    import argparse

    original = argparse.ArgumentParser.parse_args
    captured = {}

    def capture(self, *a, **kw):
        captured["parser"] = self
        raise _Stop

    argparse.ArgumentParser.parse_args = capture
    try:
        main.parse_args()
    except _Stop:
        pass
    finally:
        argparse.ArgumentParser.parse_args = original
    return captured["parser"]


class _Stop(Exception):
    pass


class TestFromConfig:
    """A logged config must be enough to reproduce its run. Without this the
    per-run config is only a record, not a reproducibility claim."""

    def _write(self, tmp_path, **overrides):
        import yaml
        config = {
            "uid": "20261031T171518-695813-fusion_channels",
            "hypothesis": "h1",
            "condition": "fusion_channels",
            "method": "fusion_channels",
            "dataset": "03.00",
            "lab": "losonczy",
            "split": "heldout",
            "seed": 7,
            "rate_hz": 7.5,
            "n_frames_loaded": 8000,
            "n_frames_total": 8000,
            "motion_correct": True,
            "background_stage": "after_dff",
            "dff_baseline": "smoothed",
            "dff_window_seconds": 4.0,
            "cp_model": "cpsam",
            "cp_diameter": 12.0,
        }
        config.update(overrides)
        path = tmp_path / "config_test.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    def _apply(self, path):
        monkey = sys.argv
        sys.argv = ["main.py", "--from-config", str(path)]
        try:
            return main.parse_args()
        finally:
            sys.argv = monkey

    def test_restores_series_and_seed(self, tmp_path):
        args = self._apply(self._write(tmp_path))
        assert args.series == "03.00"
        assert args.seed == 7

    def test_condition_selects_the_methods(self, tmp_path):
        args = self._apply(self._write(tmp_path))
        assert args.method == "both"
        assert args.fusion == "channels"

    @pytest.mark.parametrize("condition,method,fusion", [
        ("temporal_only", "correlation", "none"),
        ("morphology_only", "cellpose", "none"),
        ("fusion_decision", "both", "decision"),
        ("fusion_channels", "both", "channels"),
        ("fusion_score", "both", "score"),
    ])
    def test_every_condition_maps_back(self, tmp_path, condition, method, fusion):
        args = self._apply(self._write(tmp_path, condition=condition))
        assert (args.method, args.fusion) == (method, fusion)

    def test_full_length_run_reproduces_without_a_cap(self, tmp_path):
        """n_frames_loaded == n_frames_total means no cap was applied, so the
        rerun must not add one."""
        args = self._apply(self._write(tmp_path))
        assert args.max_frames is None

    def test_capped_run_reproduces_the_cap(self, tmp_path):
        args = self._apply(self._write(tmp_path, n_frames_loaded=100))
        assert args.max_frames == 100

    def test_preprocessing_settings_restored(self, tmp_path):
        args = self._apply(self._write(tmp_path, background_stage="none",
                                       dff_baseline="sliding",
                                       dff_window_seconds=2.5))
        assert args.background_stage == "none"
        assert args.dff_baseline == "sliding"
        assert args.dff_window_seconds == 2.5

    def test_motion_correction_flag_inverted_correctly(self, tmp_path):
        assert not self._apply(self._write(tmp_path)).no_motion_correct
        assert self._apply(
            self._write(tmp_path, motion_correct=False)).no_motion_correct

    def test_unknown_condition_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="expected one of"):
            self._apply(self._write(tmp_path, condition="something_else"))

    def test_rerun_is_tagged_as_such(self, tmp_path):
        args = self._apply(self._write(tmp_path))
        assert "rerun of" in args.notes


class TestPreflightSplitRequirement:
    """The job scripts run preflight with `set -e`, so a non-zero exit kills
    the job. A single-series check has no held-out lab by construction, and
    demanding one aborted every per-series job after 22 seconds.

    Tested against the function rather than by running the script, so the
    result does not depend on datasets or optional packages being present.
    """

    def _check(self, complete):
        from scripts.preflight import Check, check_splits
        check = Check()
        check_splits(check, ["02.00"], complete=complete)
        return check

    def test_subset_does_not_require_a_held_out_lab(self):
        assert self._check(complete=False).failures == []

    def test_subset_says_so(self, capsys):
        self._check(complete=False)
        assert "not enforced" in capsys.readouterr().out

    def test_full_set_still_requires_coverage(self):
        """The requirement is real when the whole set is being checked."""
        failures = self._check(complete=True).failures
        assert any("held-out" in f for f in failures)


class TestCellposeWeightsCheck:
    """Compute nodes have no internet, so Cellpose cannot download its
    weights: a job runs all the way through preprocessing and then dies with
    "Network is unreachable". Preflight has to catch that beforehand."""

    def test_fails_when_weights_are_absent(self, tmp_path, monkeypatch):
        from pathlib import Path
        from scripts.preflight import Check, check_cellpose_weights

        monkeypatch.delenv("CELLPOSE_LOCAL_MODELS_PATH", raising=False)
        monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

        check = Check()
        check_cellpose_weights(check)
        assert len(check.failures) == 1
        assert "download them on a login node" in check.failures[0]

    def test_passes_when_weights_are_present(self, tmp_path, monkeypatch):
        from pathlib import Path
        from scripts.preflight import Check, check_cellpose_weights

        monkeypatch.delenv("CELLPOSE_LOCAL_MODELS_PATH", raising=False)
        monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
        models = tmp_path / ".cellpose" / "models"
        models.mkdir(parents=True)
        (models / "cpsam").write_bytes(b"x" * 1024)

        check = Check()
        check_cellpose_weights(check)
        assert check.failures == []

    def test_honours_the_custom_models_path(self, tmp_path, monkeypatch):
        from pathlib import Path
        from scripts.preflight import Check, check_cellpose_weights

        custom = tmp_path / "elsewhere"
        custom.mkdir()
        (custom / "cpsam").write_bytes(b"x" * 1024)
        monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(custom))
        monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

        check = Check()
        check_cellpose_weights(check)
        assert check.failures == []
