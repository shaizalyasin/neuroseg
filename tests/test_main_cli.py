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
