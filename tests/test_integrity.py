import json

from src.data_processing import integrity


def test_raw_files_match_manifest():
    assert integrity.verify_manifest() == []


def test_verify_detects_modification(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1,2\n")
    manifest = tmp_path / "checksums.json"
    manifest.write_text(json.dumps({"x.csv": {"sha256": integrity.sha256_of(f), "bytes": 8}}))
    assert integrity.verify_manifest(manifest) == []
    f.write_text("a,b\n1,3\n")
    problems = integrity.verify_manifest(manifest)
    assert problems and "mismatch" in problems[0]


def test_verify_reports_missing_manifest(tmp_path):
    assert "manifest not found" in integrity.verify_manifest(tmp_path / "nope.json")[0]
