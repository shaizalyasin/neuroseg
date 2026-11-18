"""Tests for H2's manipulation where it meets the pipeline.

The round-trip tests carry the risk. A perturbed run whose config reproduces
as a clean one would not fail -- it would succeed and silently report a
different experiment, which is worse than an error, and it would do it to the
one claim the project makes about every row it logs.
"""

import numpy as np
import pytest
import yaml

import main as entry
from src.data_loading import load_data
from src.logger import CSV_COLUMNS


class Args:
    """Only the attributes perturb_input and apply_config touch."""

    def __init__(self, **overrides):
        self.movie = None
        self.motion_jitter = 0.0
        self.motion_drift = 0.0
        self.motion_kind = "both"
        self.motion_seed = None
        self.seed = 0
        self.no_motion_correct = False
        self.background_stage = "after_dff"
        self.dff_baseline = "smoothed"
        self.dff_window_seconds = 4.0
        self.projection = "mean"
        self.cp_model = "cpsam"
        self.cp_diameter = None
        self.corr_threshold = "q88"
        self.corr_min_area = 20
        self.corr_max_area = 500
        self.fuse_score_weight = 0.5
        self.max_frames = None
        self.hypothesis = "baseline"
        self.notes = ""
        for key, value in overrides.items():
            setattr(self, key, value)


def spot_stack(n_frames=12, size=24):
    stack = np.zeros((n_frames, size, size), dtype=np.float32)
    stack[:, size // 2, size // 2] = 100.0
    return stack


class TestNoPerturbation:

    def test_clean_run_is_untouched(self):
        stack = spot_stack()
        out, injected, record = perturb(stack, Args())
        assert out is stack
        assert injected is None
        assert record["perturbation"] == "none"

    def test_clean_run_logs_blank_fields_not_zeros(self):
        """A logged 0.0 jitter would read as motion that was injected and
        happened to be zero, not as a run with no motion stage at all."""
        _, _, record = perturb(spot_stack(), Args())
        assert record["motion_jitter_px"] == ""
        assert record["motion_drift_px"] == ""
        assert record["movie_source"] == ""


class TestMotionInjection:

    def test_motion_moves_the_image(self):
        stack = spot_stack()
        before = stack.copy()
        out, injected, record = perturb(stack, Args(motion_jitter=3.0))
        assert injected is not None
        assert injected.shape == (stack.shape[0], 2)
        assert not np.array_equal(out, before)
        assert record["perturbation"] == "motion"

    def test_drift_alone_counts_as_motion(self):
        _, injected, record = perturb(spot_stack(), Args(motion_drift=4.0))
        assert injected is not None
        assert record["motion_drift_px"] == 4.0

    def test_settings_are_recorded(self):
        _, _, record = perturb(spot_stack(),
                               Args(motion_jitter=2.0, motion_drift=5.0,
                                    motion_kind="jitter", motion_seed=7))
        assert record["motion_jitter_px"] == 2.0
        assert record["motion_drift_px"] == 5.0
        assert record["motion_kind"] == "jitter"
        assert record["motion_seed"] == 7

    def test_motion_seed_defaults_to_the_run_seed(self):
        _, _, record = perturb(spot_stack(), Args(motion_jitter=1.0, seed=3))
        assert record["motion_seed"] == 3

    def test_motion_seed_overrides_the_run_seed(self):
        _, _, record = perturb(spot_stack(),
                               Args(motion_jitter=1.0, seed=3, motion_seed=9))
        assert record["motion_seed"] == 9

    def test_same_seed_gives_the_same_stack(self):
        a, _, _ = perturb(spot_stack(), Args(motion_jitter=2.0, motion_seed=1))
        b, _, _ = perturb(spot_stack(), Args(motion_jitter=2.0, motion_seed=1))
        assert np.array_equal(a, b)

    def test_different_seeds_differ(self):
        a, _, _ = perturb(spot_stack(), Args(motion_jitter=2.0, motion_seed=1))
        b, _, _ = perturb(spot_stack(), Args(motion_jitter=2.0, motion_seed=2))
        assert not np.array_equal(a, b)


class TestMovieSubstitution:

    def test_movie_replaces_the_stack(self, tmp_path):
        path = tmp_path / "denoised.npy"
        replacement = spot_stack() * 3.0
        np.save(path, replacement)
        out, _, record = perturb(spot_stack(), Args(movie=str(path)))
        assert np.allclose(out, replacement)
        assert record["perturbation"] == "movie"
        assert record["movie_source"] == str(path)

    def test_wrong_shape_is_refused(self, tmp_path):
        """The ground truth describes the original field; a different shape
        cannot be scored against it."""
        path = tmp_path / "wrong.npy"
        np.save(path, spot_stack(n_frames=12, size=16))
        with pytest.raises(ValueError, match="shape"):
            perturb(spot_stack(n_frames=12, size=24), Args(movie=str(path)))

    def test_wrong_frame_count_is_refused(self, tmp_path):
        path = tmp_path / "short.npy"
        np.save(path, spot_stack(n_frames=5))
        with pytest.raises(ValueError, match="shape"):
            perturb(spot_stack(n_frames=12), Args(movie=str(path)))

    def test_movie_and_motion_together_are_named(self, tmp_path):
        path = tmp_path / "denoised.npy"
        np.save(path, spot_stack())
        _, _, record = perturb(spot_stack(),
                               Args(movie=str(path), motion_jitter=1.0))
        assert record["perturbation"] == "movie+motion"

    def test_npy_loads_as_float32(self, tmp_path):
        path = tmp_path / "m.npy"
        np.save(path, np.ones((3, 4, 4), dtype=np.uint16))
        assert load_data(str(path)).dtype == np.float32

    def test_missing_npy_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_data(str(tmp_path / "absent.npy"))


class TestConfigRoundTrip:
    """A config file alone must reproduce the run it describes."""

    @staticmethod
    def write(tmp_path, **extra):
        config = {"condition": "temporal_only", "dataset": "02.00",
                  "seed": 0, "uid": "test-uid", "motion_correct": True}
        config.update(extra)
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    def test_motion_settings_survive(self, tmp_path):
        path = self.write(tmp_path, motion_jitter_px=2.5, motion_drift_px=6.0,
                          motion_kind="jitter", motion_seed=4,
                          perturbation="motion")
        args = entry.apply_config(Args(), str(path))
        assert args.motion_jitter == 2.5
        assert args.motion_drift == 6.0
        assert args.motion_kind == "jitter"
        assert args.motion_seed == 4

    def test_movie_source_survives(self, tmp_path):
        path = self.write(tmp_path, movie_source="/data/denoised_02.00.tif",
                          perturbation="movie")
        args = entry.apply_config(Args(), str(path))
        assert args.movie == "/data/denoised_02.00.tif"

    def test_clean_config_reproduces_clean(self, tmp_path):
        """The failure that would not announce itself: a config describing a
        clean run must reproduce one, even when the command line that
        launched the rerun asked for motion. Otherwise the rerun is a
        mixture of the logged run and the flags that happened to be set."""
        path = self.write(tmp_path)
        args = entry.apply_config(Args(motion_jitter=9.0, motion_drift=9.0,
                                       motion_kind="jitter", motion_seed=5,
                                       movie="/stale/path.tif"), str(path))
        assert args.motion_jitter == 0.0
        assert args.motion_drift == 0.0
        assert args.motion_seed is None
        assert args.motion_kind == "both"
        assert args.movie is None

    def test_motion_config_overrides_a_clean_command_line(self, tmp_path):
        path = self.write(tmp_path, motion_jitter_px=1.5, motion_kind="drift")
        args = entry.apply_config(Args(), str(path))
        assert args.motion_jitter == 1.5
        assert args.motion_kind == "drift"

    def test_blank_fields_do_not_become_zero_motion(self, tmp_path):
        path = self.write(tmp_path, motion_jitter_px="", motion_drift_px="",
                          motion_seed="")
        args = entry.apply_config(Args(), str(path))
        assert args.motion_jitter == 0.0
        assert args.motion_seed is None


class TestLogSchema:

    @pytest.mark.parametrize("column", [
        "perturbation", "motion_jitter_px", "motion_drift_px", "motion_kind",
        "motion_seed", "motion_recovery", "movie_source"])
    def test_column_is_in_the_schema(self, column):
        """Without a column the field still reaches the CSV, but appended
        after every run's own extras, so the column order varies by run."""
        assert column in CSV_COLUMNS

    def test_every_recorded_key_has_a_column(self):
        _, _, record = perturb(spot_stack(), Args(motion_jitter=1.0))
        record["motion_recovery"] = 0.9
        for key in record:
            assert key in CSV_COLUMNS, key


def perturb(stack, args):
    return entry.perturb_input(stack, args, "02.00")
