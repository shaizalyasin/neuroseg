"""Tests for the denoiser wrapper's own logic.

The library is not importable here, since it lives in a separate virtualenv
on the cluster, so these cover the parts this repository is responsible for:
getting the movie in at the right dtype, and finding what the library
produced. Both stages write into timestamped directories whose names are
built at runtime, so "what did it just make" is a question with a wrong
answer available, and a wrong answer there would denoise one recording and
score another.
"""

import numpy as np
import pytest
import tifffile

from scripts.denoise import (as_input_dtype, existing_input, find_denoised,
                             model_folder, newest_directory, write_input,
                             write_stack)


class TestAsInputDtype:

    def test_returns_sixteen_bit(self):
        stack = np.array([[[0.0, 1.0], [2.0, 3.0]]], dtype=np.float32)
        assert as_input_dtype(stack).dtype == np.uint16

    def test_values_are_rounded_not_truncated(self):
        stack = np.array([[[1.6, 2.4]]], dtype=np.float32)
        assert list(as_input_dtype(stack).ravel()) == [2, 2]

    def test_round_trip_is_lossless_for_integer_data(self):
        """Neurofinder frames are 16-bit; load_neurofinder widens them to
        float32 for the pipeline, and this must put them back unchanged."""
        original = np.random.default_rng(0).integers(
            0, 4096, (4, 8, 8)).astype(np.uint16)
        assert np.array_equal(as_input_dtype(original.astype(np.float32)),
                              original)

    def test_negative_values_are_refused(self):
        """Clipping here would silently change the movie before the denoiser
        saw it, and the raw and denoised arms would stop being comparable."""
        with pytest.raises(ValueError, match="16-bit"):
            as_input_dtype(np.array([[[-1.0, 5.0]]], dtype=np.float32))

    def test_values_above_the_range_are_refused(self):
        with pytest.raises(ValueError, match="16-bit"):
            as_input_dtype(np.array([[[70000.0]]], dtype=np.float32))

    def test_non_finite_values_do_not_defeat_the_range_check(self):
        with pytest.raises(ValueError, match="16-bit"):
            as_input_dtype(np.array([[[np.nan, -3.0]]], dtype=np.float32))


class TestWriteInput:

    def test_writes_one_multipage_tiff(self, tmp_path):
        stack = np.arange(4 * 6 * 6, dtype=np.float32).reshape(4, 6, 6)
        target = write_input(stack, tmp_path / "input")
        assert target.exists()
        assert tifffile.imread(target).shape == (4, 6, 6)

    def test_folder_holds_only_that_movie(self, tmp_path):
        """It reads every tif in the folder, so a leftover would be denoised
        as a second recording."""
        directory = tmp_path / "input"
        directory.mkdir()
        (directory / "stale.tif").write_bytes(b"x")
        write_input(np.zeros((3, 4, 4), dtype=np.float32), directory)
        assert [p.name for p in directory.iterdir()] == ["movie.tif"]

    @pytest.mark.parametrize("n_frames", [1, 2, 3, 4, 5, 9])
    def test_frames_stay_frames_whatever_the_count(self, tmp_path, n_frames):
        """tifffile reads a leading axis of 3 or 4 as colour channels unless
        told otherwise, and a stack tagged as colour reads back with its
        axes permuted, scoring the wrong frames against the labels."""
        stack = np.arange(n_frames * 5 * 7,
                          dtype=np.float32).reshape(n_frames, 5, 7)
        target = write_input(stack, tmp_path / f"in{n_frames}")
        back = tifffile.imread(target)
        assert back.shape == (n_frames, 5, 7) if n_frames > 1 else \
            back.shape in ((5, 7), (1, 5, 7))
        assert np.array_equal(back.reshape(n_frames, 5, 7),
                              stack.astype(np.uint16))

    def test_writing_a_stack_emits_no_colour_warning(self, tmp_path):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            write_stack(tmp_path / "s.tif",
                        np.zeros((4, 6, 6), dtype=np.uint16))

    def test_content_survives_the_round_trip(self, tmp_path):
        stack = np.random.default_rng(1).integers(
            0, 1000, (5, 8, 8)).astype(np.float32)
        target = write_input(stack, tmp_path / "input")
        assert np.array_equal(tifffile.imread(target), stack.astype(np.uint16))


class TestNewestDirectory:

    def test_finds_the_one_that_appeared(self, tmp_path):
        (tmp_path / "old").mkdir()
        before = [tmp_path / "old"]
        (tmp_path / "new").mkdir()
        assert newest_directory(tmp_path, before=before).name == "new"

    def test_ignores_everything_that_was_already_there(self, tmp_path):
        """Two runs into one pth directory: picking by time alone would
        return the previous run's model whenever this one wrote nothing."""
        (tmp_path / "first").mkdir()
        assert newest_directory(tmp_path,
                                before=[tmp_path / "first"]) is None

    def test_files_are_not_directories(self, tmp_path):
        (tmp_path / "model.pth").write_bytes(b"x")
        assert newest_directory(tmp_path, before=[]) is None

    def test_missing_parent_is_not_an_error(self, tmp_path):
        assert newest_directory(tmp_path / "absent") is None

    def test_without_before_it_takes_the_newest(self, tmp_path):
        import os
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        os.utime(tmp_path / "b", (2_000_000_000, 2_000_000_000))
        assert newest_directory(tmp_path).name == "b"


class TestFindDenoised:

    def test_finds_the_output_however_deeply_nested(self, tmp_path):
        nested = tmp_path / "DataFolderIs_x_202611" / "best_model"
        nested.mkdir(parents=True)
        target = nested / "movie_best_output.tif"
        target.write_bytes(b"x")
        assert find_denoised(tmp_path) == target

    def test_nothing_produced_is_none_not_a_crash(self, tmp_path):
        assert find_denoised(tmp_path) is None

    def test_two_outputs_are_refused_rather_than_guessed(self, tmp_path):
        """A leftover tree from an earlier run would otherwise be picked by
        timestamp, which is a guess at which recording was denoised."""
        for name in ("run_a", "run_b"):
            folder = tmp_path / name
            folder.mkdir()
            (folder / "movie_best_output.tif").write_bytes(b"x")
        with pytest.raises(RuntimeError, match="expected"):
            find_denoised(tmp_path)

    def test_other_tiffs_are_not_mistaken_for_output(self, tmp_path):
        (tmp_path / "movie.tif").write_bytes(b"x")
        assert find_denoised(tmp_path) is None


class TestExistingInput:
    """Only consulted when training is skipped after a crash, where the input
    copy on disk was written by the run that trained the model. Reusing the
    wrong one would denoise a different recording than the model was trained
    on, with nothing failing."""

    @staticmethod
    def copy(directory, shape):
        write_input(np.zeros(shape, dtype=np.float32), directory)

    def test_a_matching_copy_is_reused(self, tmp_path):
        self.copy(tmp_path / "input", (6, 8, 8))
        assert existing_input(tmp_path / "input", (6, 8, 8)) is True

    def test_a_missing_copy_is_not(self, tmp_path):
        assert existing_input(tmp_path / "input", (6, 8, 8)) is False

    def test_a_different_frame_count_is_refused(self, tmp_path):
        self.copy(tmp_path / "input", (6, 8, 8))
        assert existing_input(tmp_path / "input", (7, 8, 8)) is False

    def test_a_different_field_is_refused(self, tmp_path):
        self.copy(tmp_path / "input", (6, 8, 8))
        assert existing_input(tmp_path / "input", (6, 8, 9)) is False

    def test_an_unreadable_copy_is_rewritten_rather_than_trusted(self,
                                                                tmp_path):
        """A task killed mid-write leaves a truncated TIFF. Treating that as
        absent costs one rewrite; treating it as present hands the library a
        half-movie."""
        directory = tmp_path / "input"
        directory.mkdir()
        (directory / "movie.tif").write_bytes(b"nowhere near a tiff")
        assert existing_input(directory, (6, 8, 8)) is False


class TestModelFolder:
    """Training saves weights every epoch, so an interrupted run has a usable
    model on disk. Naming it wrongly would either retrain for hours or run
    inference with an untrained network."""

    @staticmethod
    def saved(pth_dir, name, epochs):
        folder = pth_dir / name
        folder.mkdir(parents=True)
        for epoch in range(1, epochs + 1):
            (folder / f"E_{epoch:02d}_Iter_6176.pth").write_bytes(b"weights")
        return folder

    def test_a_name_resolves_under_the_model_directory(self, tmp_path):
        self.saved(tmp_path, "input_202611192241", 10)
        folder, weights = model_folder("input_202611192241", tmp_path)
        assert folder == tmp_path / "input_202611192241"
        assert len(weights) == 10

    def test_an_absolute_path_is_taken_as_given(self, tmp_path):
        made = self.saved(tmp_path / "elsewhere", "run", 2)
        folder, _ = model_folder(str(made), tmp_path)
        assert folder == made

    def test_the_last_epoch_sorts_last(self, tmp_path):
        """The library runs the newest model, and this reports which one that
        is. Zero-padded names sort correctly; unpadded ones would put epoch
        10 before epoch 2 and the log would name the wrong weights."""
        self.saved(tmp_path, "run", 10)
        _, weights = model_folder("run", tmp_path)
        assert weights[-1].name == "E_10_Iter_6176.pth"

    def test_a_missing_folder_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="No model folder"):
            model_folder("never_trained", tmp_path)

    def test_a_folder_with_no_weights_is_refused(self, tmp_path):
        """Training that died inside its first epoch leaves the folder and no
        .pth. Inference would then run an untrained network and produce a
        movie that looks denoised."""
        (tmp_path / "run").mkdir()
        with pytest.raises(ValueError, match="no .pth"):
            model_folder("run", tmp_path)
