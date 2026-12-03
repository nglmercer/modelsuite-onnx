import argparse
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("convert_unlimited_svg", Path(__file__).parents[1] / "scripts" / "convert_unlimited_svg.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def fake_snapshot(root, text="model"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "encoder").mkdir()
    (root / "encoder" / "model.onnx").write_text(text)


def test_download_publish_populates_an_empty_output_without_inventory_files(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, revision=None, local_dir=None: fake_snapshot(local_dir, revision or "model"))
    out = tmp_path / "out"
    script.download_published(argparse.Namespace(output=out, published_revision="rev", zip=True))
    assert (out / "encoder" / "model.onnx").read_text() == "rev"
    assert (out / "REPACKAGED.txt").is_file()
    assert not list(out.glob("*.published-files")) and not (out / ".modelsuite-published-files").exists()


def test_download_publish_refuses_to_replace_a_non_empty_directory(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, revision=None, local_dir=None: fake_snapshot(local_dir))
    out = tmp_path / "out"
    out.mkdir()
    (out / "important.txt").write_text("do not delete")
    with pytest.raises(SystemExit, match="not empty"):
        script.download_published(argparse.Namespace(output=out, published_revision=None, zip=False))
    assert (out / "important.txt").read_text() == "do not delete"
    assert not (out / "encoder").exists()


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
