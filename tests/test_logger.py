"""Tests for src/logger.py

The experiment log is a deliverable, not a build artefact: the table and the
per-run configuration that reproduces each row have to be visible to anyone
who clones the repository. These tests pin that down, because the log
previously went to the output directory, which is not in git, so a clone
showed no experimental record at all.
"""

import csv
import json
from pathlib import Path

import pytest

from src import logger
from src.config import experiments_root, output_root


@pytest.fixture
def temp_log(tmp_path, monkeypatch):
    """Redirect the log into a temporary directory."""
    monkeypatch.setattr(logger, "experiments_root", lambda: tmp_path)
    return tmp_path


class TestLogLocation:

    def test_log_lives_in_the_repository(self):
        """Not under results/ or $NEUROSEG_OUTPUT, or a clone shows nothing.

        Anchored on the repository itself rather than on `output_root`.
        Those two share a parent only while NEUROSEG_OUTPUT is unset, so
        comparing them failed on the cluster, where every job exports it --
        a correctly placed log reported as a broken one.
        """
        repository = Path(__file__).resolve().parent.parent
        assert experiments_root() == repository / "experiments"

    @pytest.mark.parametrize("output", [None, "/somewhere/else"])
    def test_log_is_never_inside_the_output_tree(self, monkeypatch, output):
        """What the location is actually for: bulk outputs are not in git,
        so a log written under them is invisible to anyone who clones."""
        if output is None:
            monkeypatch.delenv("NEUROSEG_OUTPUT", raising=False)
        else:
            monkeypatch.setenv("NEUROSEG_OUTPUT", output)
        assert output_root() not in experiments_root().parents

    def test_not_redirectable_by_environment(self, monkeypatch):
        """Pointing it at $WORK would put the log back outside the repo."""
        monkeypatch.setenv("NEUROSEG_OUTPUT", "/somewhere/else")
        monkeypatch.setenv("NEUROSEG_EXPERIMENTS", "/somewhere/else")
        assert experiments_root().name == "experiments"
        assert "somewhere" not in str(experiments_root())

    def test_directories_created_on_demand(self, temp_log):
        assert logger.configs_dir().is_dir()
        assert logger.metrics_dir().is_dir()


class TestNewUid:

    def test_unique(self):
        assert len({logger.new_uid() for _ in range(50)}) == 50

    def test_includes_slurm_ids_when_present(self, monkeypatch):
        """Array tasks must not collide, which a counter could not guarantee."""
        monkeypatch.setenv("SLURM_JOB_ID", "12345")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
        uid = logger.new_uid()
        assert "j12345" in uid
        assert "t7" in uid


class TestLogRun:

    def _run(self, temp_log, uid="test-uid", **overrides):
        config = {"hypothesis": "h1", "condition": "morphology_only",
                  "dataset": "02.00", "seed": 0, "method": "cellpose"}
        config.update(overrides)
        metrics = {"f1_centroid": 0.5, "n_gt": 10, "n_pred": 8}
        return logger.log_run(uid, config, metrics, rebuild_csv=False)

    def test_writes_config_and_metrics(self, temp_log):
        self._run(temp_log)
        assert (temp_log / "configs" / "config_test-uid.yaml").exists()
        assert (temp_log / "metrics" / "test-uid.json").exists()

    def test_config_carries_its_own_uid(self, temp_log):
        """A config file alone must be enough to reproduce the run."""
        import yaml
        path = self._run(temp_log)
        assert yaml.safe_load(path.read_text())["uid"] == "test-uid"

    def test_metrics_record_merges_config_and_scores(self, temp_log):
        self._run(temp_log)
        record = json.loads((temp_log / "metrics" / "test-uid.json").read_text())
        assert record["dataset"] == "02.00"
        assert record["f1_centroid"] == 0.5
        assert "timestamp" in record

    def test_numpy_values_are_serialisable(self, temp_log):
        import numpy as np
        logger.log_run("np-uid", {"dataset": "02.00"},
                       {"f1_centroid": np.float32(0.25),
                        "matches_centroid": [np.int64(3), None]},
                       rebuild_csv=False)
        record = json.loads((temp_log / "metrics" / "np-uid.json").read_text())
        assert record["f1_centroid"] == pytest.approx(0.25)

    def test_each_run_writes_only_its_own_files(self, temp_log):
        """Concurrent array tasks must not contend for one file."""
        self._run(temp_log, uid="a")
        self._run(temp_log, uid="b")
        assert len(list((temp_log / "metrics").glob("*.json"))) == 2


class TestRebuildCsv:

    def test_one_row_per_run(self, temp_log):
        for uid in ("a", "b", "c"):
            logger.log_run(uid, {"dataset": "02.00", "seed": 0},
                           {"f1_centroid": 0.5}, rebuild_csv=False)
        target = logger.rebuild_experiments_csv()
        rows = list(csv.DictReader(open(target)))
        assert len(rows) == 3

    def test_csv_sits_beside_the_configs(self, temp_log):
        logger.log_run("a", {"dataset": "02.00"}, {}, rebuild_csv=False)
        assert logger.rebuild_experiments_csv().parent == temp_log

    def test_idempotent(self, temp_log):
        logger.log_run("a", {"dataset": "02.00"}, {"f1_centroid": 0.5},
                       rebuild_csv=False)
        first = logger.rebuild_experiments_csv().read_text()
        second = logger.rebuild_experiments_csv().read_text()
        assert first == second

    def test_per_neuron_lists_stay_out_of_the_csv(self, temp_log):
        """They belong in the metrics JSON, not in a spreadsheet cell."""
        logger.log_run("a", {"dataset": "02.00"},
                       {"matches_centroid": [1, None, 3]}, rebuild_csv=False)
        header = open(logger.rebuild_experiments_csv()).readline()
        assert "matches_centroid" not in header

    def test_unknown_metrics_still_appear(self, temp_log):
        """Adding a metric must never silently drop it from the table."""
        logger.log_run("a", {"dataset": "02.00"},
                       {"brand_new_metric": 1.0}, rebuild_csv=False)
        header = open(logger.rebuild_experiments_csv()).readline()
        assert "brand_new_metric" in header

    def test_skips_during_array_tasks_by_default(self, temp_log, monkeypatch):
        """19 jobs finishing together must not all rewrite one file."""
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
        logger.log_run("a", {"dataset": "02.00"}, {"f1_centroid": 0.1})
        assert not (temp_log / "experiments.csv").exists()

    def test_rebuilds_outside_array_tasks(self, temp_log, monkeypatch):
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
        logger.log_run("a", {"dataset": "02.00"}, {"f1_centroid": 0.1})
        assert (temp_log / "experiments.csv").exists()


class TestSnrSummary:

    def test_ignores_nan(self):
        import numpy as np
        out = logger.snr_summary([1.0, 2.0, np.nan, 3.0])
        assert out["mean_snr"] == pytest.approx(2.0)

    def test_empty(self):
        assert logger.snr_summary([])["mean_snr"] == ""
