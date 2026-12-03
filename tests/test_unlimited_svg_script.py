import argparse
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("convert_unlimited_svg", Path(__file__).parents[1] / "scripts" / "convert_unlimited_svg.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_download_publish_replaces_only_tracked_files_and_preserves_local_files(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def fake_snapshot(repo_id, revision=None, local_dir=None):
        root = Path(local_dir)
        (root / "encoder").mkdir(parents=True)
        (root / "encoder" / "model.onnx").write_text(revision or "new")
        if revision == "old":
            (root / "stale.txt").write_text("stale")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    out = tmp_path / "out"
    args = argparse.Namespace(output=out, published_revision="old")
    script.download_published(args)
    assert (out / "stale.txt").is_file()
    (out / "local-notes.txt").write_text("keep")

    args.published_revision = "new"
    script.download_published(args)
    assert not (out / "stale.txt").exists()
    assert (out / "local-notes.txt").read_text() == "keep"
    assert (out / "encoder" / "model.onnx").read_text() == "new"


def test_download_publish_refuses_to_replace_an_untracked_non_empty_directory(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def fake_snapshot(repo_id, revision=None, local_dir=None):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "model.onnx").write_text("model")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    out = tmp_path / "out"
    out.mkdir()
    (out / "important.txt").write_text("do not delete")
    with pytest.raises(SystemExit, match="not empty"):
        script.download_published(argparse.Namespace(output=out, published_revision=None))
    assert (out / "important.txt").is_file()


def test_2048_validated_conversion_fails_before_expensive_work(tmp_path):
    args = argparse.Namespace(image_size=2048, decoder_mode="both", workdir=tmp_path / "work", output=tmp_path / "out",
                              install_deps=False, revision="x", cache_slots=32768, encoder_fp16=False)
    with pytest.raises(SystemExit, match="512-slot cache"):
        script.convert(args)
    assert not (tmp_path / "work").exists()



def test_decoder_validate_fail_text_is_treated_as_failure(monkeypatch, tmp_path, capsys):
    class Proc:
        returncode = 0
        stdout = "VALIDATE FAIL (graph=True, fp16=False)"

    monkeypatch.setattr(script.subprocess, "run", lambda *a, **k: Proc())
    with pytest.raises(SystemExit, match="parity validation failed"):
        script.run_parity_gate(["python", "export_decoder.py"], tmp_path)
    assert "VALIDATE FAIL" in capsys.readouterr().out



def test_tracked_inventory_cannot_delete_outside_output(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def fake_snapshot(repo_id, revision=None, local_dir=None):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "model.onnx").write_text("model")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "out.published-files").write_text("../victim.txt\n")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    with pytest.raises(SystemExit, match="invalid tracked artifact path"):
        script.download_published(argparse.Namespace(output=out, published_revision=None, zip=False))
    assert victim.read_text() == "keep"


def test_zip_mode_rejects_untracked_local_files(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def fake_snapshot(repo_id, revision=None, local_dir=None):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "model.onnx").write_text("model")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    out = tmp_path / "out"
    args = argparse.Namespace(output=out, published_revision=None, zip=False)
    script.download_published(args)
    (out / "notes.txt").write_text("local")
    args.zip = True
    with pytest.raises(SystemExit, match="not part of the published artifact"):
        script.download_published(args)
    assert (out / "notes.txt").is_file()
