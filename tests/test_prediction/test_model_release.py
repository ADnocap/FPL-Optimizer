"""scripts/model_release.py: the archive is reproducible, verified and swapped in safely."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mr():
    spec = importlib.util.spec_from_file_location("model_release_under_test",
                                                  REPO / "scripts" / "model_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model(root: Path, trained: str = "2026-12-11T21:00:00+00:00") -> Path:
    d = root / "prod"
    (d / "e60").mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({
        "kind": "minutes_blend", "trained_utc": trained, "current_season": "2026-27",
        "current_season_gws": [1, 2, 3], "n_features": 121}), encoding="utf-8")
    (d / "training_report.json").write_text(json.dumps({
        "eval_2025-26": {"gw_spearman": 0.74166}, "eval_fold2_2024-25": {"gw_spearman": 0.73205},
        "prod": {"kind": "minutes_blend"}}), encoding="utf-8")
    (d / "e60" / "DEF.lgb").write_text("tree\n" * 50, encoding="utf-8")
    (d / "minutes.lgb").write_text("tree\n" * 20, encoding="utf-8")
    return d


class TestArchive:
    def test_same_model_gives_the_same_archive(self, mr, tmp_path):
        d = _model(tmp_path)
        a = mr.build_archive(d, tmp_path / "a.zip")
        (d / "minutes.lgb").touch()  # a new timestamp must not change the archive
        b = mr.build_archive(d, tmp_path / "b.zip")
        assert a == b

    def test_a_changed_file_changes_the_hash(self, mr, tmp_path):
        d = _model(tmp_path)
        a = mr.build_archive(d, tmp_path / "a.zip")
        (d / "minutes.lgb").write_text("other", encoding="utf-8")
        assert mr.build_archive(d, tmp_path / "b.zip") != a

    def test_logs_are_left_out(self, mr, tmp_path):
        import zipfile

        d = _model(tmp_path)
        (d / "train.log").write_text("Features from cache C:\\Users\\someone\\x.parquet", encoding="utf-8")
        mr.build_archive(d, tmp_path / "a.zip")
        assert "train.log" not in zipfile.ZipFile(tmp_path / "a.zip").namelist()

    def test_a_json_quoting_a_local_path_stops_the_build(self, mr, tmp_path):
        d = _model(tmp_path)
        (d / "serving_reference.json").write_text(
            '{"data_dir": "C:\\\\Users\\\\someone\\\\OneDrive\\\\data"}', encoding="utf-8")
        with pytest.raises(SystemExit):
            mr.build_archive(d, tmp_path / "a.zip")
        assert not (tmp_path / "a.zip").exists()

    def test_a_directory_without_metadata_is_refused(self, mr, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(SystemExit):
            mr.build_archive(tmp_path / "empty", tmp_path / "x.zip")


class TestInstall:
    def test_round_trip_and_previous_model_kept(self, mr, tmp_path):
        src = _model(tmp_path / "src")
        digest = mr.build_archive(src, tmp_path / "m.zip")
        target = tmp_path / "models" / "prod_2026-27"
        target.mkdir(parents=True)
        (target / "metadata.json").write_text('{"trained_utc": "old"}', encoding="utf-8")
        mr.install_archive(tmp_path / "m.zip", target, digest)
        assert (target / "e60" / "DEF.lgb").read_text(encoding="utf-8") == "tree\n" * 50
        prev = target.with_name("prod_2026-27.prev")
        assert json.loads((prev / "metadata.json").read_text(encoding="utf-8"))["trained_utc"] == "old"
        assert not target.with_name("prod_2026-27.staging").exists()

    def test_wrong_hash_installs_nothing(self, mr, tmp_path):
        src = _model(tmp_path / "src")
        mr.build_archive(src, tmp_path / "m.zip")
        target = tmp_path / "models" / "prod_2026-27"
        with pytest.raises(SystemExit):
            mr.install_archive(tmp_path / "m.zip", target, "0" * 64)
        assert not target.exists()


class TestManifest:
    def test_summary_reads_training_time_and_holdouts(self, mr, tmp_path):
        s = mr.model_summary(_model(tmp_path))
        assert s["trained_utc"] == "2026-12-11T21:00:00+00:00"
        assert s["holdout_gw_spearman"] == {"2025-26": 0.7417, "2024-25": 0.732}

    def test_local_model_compared_by_training_time(self, mr, tmp_path):
        d = _model(tmp_path)
        manifest = tmp_path / "MODEL_OF_RECORD.json"
        assert mr.local_matches_manifest(d, manifest) is None
        manifest.write_text('{"trained_utc": "2026-12-11T21:00:00+00:00"}', encoding="utf-8")
        assert mr.local_matches_manifest(d, manifest) is True
        manifest.write_text('{"trained_utc": "2026-09-25T02:16:03+00:00"}', encoding="utf-8")
        assert mr.local_matches_manifest(d, manifest) is False
