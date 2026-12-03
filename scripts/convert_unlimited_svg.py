#!/usr/bin/env python3
"""Convert baidu/Unlimited-SVG to the validated two-graph ONNX layout.

This is an orchestration wrapper around Wesley Matos' MIT-licensed, parity-gated exporter at
https://github.com/wesleymatosdev/unlimited-svg-web (pinned below). Unlimited-SVG is a custom
vision-language/MoE checkpoint; the generic Transformers exporter cannot trace it correctly.

The full export needs the 6.3 GiB upstream checkpoint and roughly 48 GiB RAM for the decoder
validation/export path. Use --download-published only when you intentionally want to re-package the
already-published conversion instead of converting the weights yourself.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

EXPORTER_REPO = "https://github.com/wesleymatosdev/unlimited-svg-web.git"
EXPORTER_COMMIT = "2c29524bd1237a1655c275ea4fa5452f87ff5eac"
UPSTREAM_MODEL = "baidu/Unlimited-SVG"
UPSTREAM_REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
PUBLISHED_MODEL = "wesleymatosdev/Unlimited-SVG-ONNX"

DEPS = [
    "torch==2.6.0", "torchvision==0.21.0", "transformers==4.46.3", "tokenizers==0.20.3",
    "safetensors==0.8.0", "pillow>=10", "einops>=0.8", "addict>=2.4", "easydict>=1.13",
    "accelerate>=1.0", "requests>=2.32", "huggingface_hub>=0.36", "onnx>=1.16", "onnxruntime>=1.20",
]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def clone_exporter(work: Path) -> Path:
    repo = work / "unlimited-svg-web"
    if not (repo / ".git").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", EXPORTER_REPO, str(repo)])
    run(["git", "fetch", "--depth", "1", "origin", EXPORTER_COMMIT], cwd=repo)
    run(["git", "checkout", "--detach", EXPORTER_COMMIT], cwd=repo)
    return repo


def install_deps(venv: Path) -> Path:
    py = venv / "bin" / "python"
    if not py.exists():
        run([sys.executable, "-m", "venv", str(venv)])
    run([str(py), "-m", "pip", "install", "-U", "pip"])
    run([str(py), "-m", "pip", "install", *DEPS, "--extra-index-url", "https://download.pytorch.org/whl/cpu"])
    return py


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def download_weight(repo: Path, revision: str) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required: pip install 'huggingface_hub>=0.36'") from exc
    src = Path(hf_hub_download(UPSTREAM_MODEL, "model-00001-of-000001.safetensors", revision=revision))
    dst = repo / "weights" / "hf" / "model-00001-of-000001.safetensors"
    hardlink_or_copy(src, dst)
    return dst


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def write_provenance(out: Path, args: argparse.Namespace) -> None:
    text = f"""# Unlimited-SVG ONNX conversion artifact

Source model: https://huggingface.co/{UPSTREAM_MODEL} (`{args.revision}`)
Exporter: {EXPORTER_REPO} (`{EXPORTER_COMMIT}`, MIT license)
Image size: {args.image_size}; decoder cache slots: {args.cache_slots}

The encoder and decoder graphs were produced by the exporter's parity-gated scripts
(`scripts/export_encoder.py`, `scripts/export_decoder.py`). Read those reports in the terminal/log:
the export is intentionally refused when the ONNX output does not reproduce the PyTorch reference.

Licenses: upstream model/code is MIT (see `LICENSE-upstream`); the exporter is MIT
(see `LICENSE-exporter`). Preserve both notices when redistributing the converted weights.
"""
    (out / "CONVERSION.md").write_text(text)


def convert(args: argparse.Namespace) -> Path:
    work = args.workdir.resolve()
    out = args.output.resolve()
    repo = clone_exporter(work)
    py = install_deps(work / ".venv") if args.install_deps else Path(sys.executable)
    download_weight(repo, args.revision)

    enc_cmd = [str(py), "scripts/export_encoder.py", "--mode", "both", "--size", str(args.image_size)]
    if args.encoder_fp16:
        enc_cmd.append("--fp16")
    run(enc_cmd, cwd=repo)
    run([str(py), "scripts/export_decoder.py", "--mode", args.decoder_mode, "--cache-slots", str(args.cache_slots)], cwd=repo)

    out.mkdir(parents=True, exist_ok=True)
    copy_tree(repo / "web" / "models" / "encoder", out / "encoder")
    copy_tree(repo / "web" / "models" / "decoder", out / "decoder")
    for name in ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(repo / "unlsvg" / name, out / name)
    shutil.copy2(repo / "LICENSE", out / "LICENSE-exporter")
    try:
        from huggingface_hub import hf_hub_download
        lic = Path(hf_hub_download(UPSTREAM_MODEL, "LICENSE", revision=args.revision))
        shutil.copy2(lic, out / "LICENSE-upstream")
    except Exception as exc:
        print(f"warning: could not download upstream LICENSE: {exc}", file=sys.stderr)
    write_provenance(out, args)
    return out


def download_published(args: argparse.Namespace) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required: pip install 'huggingface_hub>=0.36'") from exc
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(PUBLISHED_MODEL, revision=args.published_revision, local_dir=out)
    shutil.rmtree(out / ".cache", ignore_errors=True)       # hub download metadata, not model content
    (out / "REPACKAGED.txt").write_text(
        f"These files were downloaded from https://huggingface.co/{PUBLISHED_MODEL}\n"
        "They are the published ONNX conversion, not a fresh conversion produced in this run.\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, required=True, help="output directory for encoder/decoder/config files")
    ap.add_argument("--workdir", type=Path, default=Path(".unlimited-svg-build"), help="temporary exporter checkout/venv directory")
    ap.add_argument("--revision", default=UPSTREAM_REVISION, help="upstream baidu/Unlimited-SVG revision")
    ap.add_argument("--image-size", type=int, choices=[1024, 2048], default=1024, help="encoder input resolution")
    ap.add_argument("--cache-slots", type=int, default=32768, help="fixed decoder KV cache slots")
    ap.add_argument("--decoder-mode", choices=["validate", "export", "both"], default="both")
    ap.add_argument("--encoder-fp16", action="store_true", help="also emit/validate an fp16 encoder copy")
    ap.add_argument("--install-deps", action="store_true", help="create an isolated venv in workdir and install the exporter dependencies")
    ap.add_argument("--download-published", action="store_true", help="re-package the existing published ONNX artifact instead of converting")
    ap.add_argument("--skip-memory-check", action="store_true", help="run even when this machine has less than the documented 48 GiB RAM")
    ap.add_argument("--published-revision", default=None, help="revision of wesleymatosdev/Unlimited-SVG-ONNX")
    ap.add_argument("--zip", action="store_true", help="write <output>.zip and <output>.zip.sha256")
    ap.add_argument("--stored", action="store_true", help="store zip entries without deflate compression (recommended for multi-GB ONNX)")
    args = ap.parse_args()

    if not args.download_published and not args.skip_memory_check and args.decoder_mode in ("export", "both"):
        try:
            import psutil
            avail = psutil.virtual_memory().total / 2**30
            if avail < 44:
                raise SystemExit(f"this machine has {avail:.1f} GiB RAM; the validated decoder export is documented for ~48 GiB. "
                                 "Use a larger machine, --skip-memory-check, or --download-published.")
        except ImportError:
            pass
    out = download_published(args) if args.download_published else convert(args)
    print(f"output: {out}")
    if args.zip:
        from modelsuite.core.archive import zip_directory
        zp, sha, total = zip_directory(out, compression="stored" if args.stored else "deflated")
        print(f"zip: {zp} ({zp.stat().st_size / 2**30:.2f} GiB; {total / 2**30:.2f} GiB uncompressed)")
        print(f"sha256: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
