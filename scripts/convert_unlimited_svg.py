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
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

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


def run_parity_gate(cmd: list[str], cwd: Path) -> None:
    """Run a validator whose upstream script prints VALIDATE FAIL without exiting nonzero."""
    print("+", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.run(list(map(str, cmd)), cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(proc.stdout, end="", flush=True)
    if proc.returncode or "VALIDATE FAIL" in proc.stdout:
        raise SystemExit("decoder parity validation failed; refusing to export or package the decoder")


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


def download_checkpoint(repo: Path, revision: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required: pip install 'huggingface_hub>=0.36'") from exc
    dst = repo / "weights" / "hf"
    dst.mkdir(parents=True, exist_ok=True)
    kwargs = {"local_dir_use_symlinks": False} if "local_dir_use_symlinks" in inspect.signature(snapshot_download).parameters else {}
    snapshot_download(UPSTREAM_MODEL, revision=revision, local_dir=dst, **kwargs)
    shutil.rmtree(dst / ".cache", ignore_errors=True)       # hub metadata, not checkpoint content
    return dst / "model-00001-of-000001.safetensors"

def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def write_provenance(out: Path, args: argparse.Namespace) -> None:
    text = f"""# Unlimited-SVG ONNX conversion artifact

Source model: https://huggingface.co/{UPSTREAM_MODEL} (`{args.revision}`)
Exporter: {EXPORTER_REPO} (`{EXPORTER_COMMIT}`, MIT license)
Image size: {args.image_size}; decoder cache slots: {args.cache_slots}

The encoder graph is always ONNX-vs-PyTorch checked. The decoder mode was `{args.decoder_mode}`:
`both` means the fp32/fp16 parity gate passed before export; `export` means that gate was intentionally skipped.
Read the terminal/log for the measured parity report.

Licenses: upstream model/code is MIT (see `LICENSE-upstream`); the exporter is MIT
(see `LICENSE-exporter`). Preserve both notices when redistributing the converted weights.
"""
    (out / "CONVERSION.md").write_text(text)


def convert(args: argparse.Namespace) -> Path:
    if args.image_size == 2048 and args.decoder_mode == "both":
        raise SystemExit("the pinned decoder validator uses a fixed 512-slot cache, too small for the 1060-token 2048 px prompt; "
                         "use --image-size 1024 for a validated conversion or --decoder-mode export for an unvalidated 2048 px export")
    work = args.workdir.resolve()
    out = args.output.resolve()
    repo = clone_exporter(work)
    py = install_deps(work / ".venv") if args.install_deps else Path(sys.executable)
    download_checkpoint(repo, args.revision)

    ref_dir = repo / "reference" / f"logo-{args.image_size}-fp32cpu"
    run([str(py), "scripts/reference.py", "--image", "weights/hf/assets/logo.png", "--size", str(args.image_size),
         "--device", "cpu", "--dtype", "fp32", "--out", str(ref_dir.relative_to(repo))], cwd=repo)

    enc_cmd = [str(py), "scripts/export_encoder.py", "--mode", "both", "--size", str(args.image_size), "--ref", str(ref_dir)]
    if args.encoder_fp16:
        enc_cmd.append("--fp16")
    run(enc_cmd, cwd=repo)
    if args.decoder_mode == "both":
        run_parity_gate([str(py), "scripts/export_decoder.py", "--mode", "validate", "--cache-slots", str(args.cache_slots), "--ref", str(ref_dir)], cwd=repo)
    if args.decoder_mode in ("export", "both"):
        run([str(py), "scripts/export_decoder.py", "--mode", "export", "--cache-slots", str(args.cache_slots), "--ref", str(ref_dir)], cwd=repo)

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


def tracked_files(marker: Path) -> list[str]:
    files = []
    for rel in marker.read_text().splitlines():
        p = PurePosixPath(rel)
        if not rel or p.is_absolute() or rel.startswith("/") or ".." in p.parts or rel in (".", "./"):
            raise SystemExit(f"invalid tracked artifact path in {marker}: {rel!r}; refusing to delete anything")
        files.append(rel)
    return files


def download_published(args: argparse.Namespace) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required: pip install 'huggingface_hub>=0.36'") from exc
    out = args.output.resolve()
    marker = out.parent / (out.name + ".published-files")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        stage = Path(td) / "artifact"
        snapshot_download(PUBLISHED_MODEL, revision=args.published_revision, local_dir=stage)
        shutil.rmtree(stage / ".cache", ignore_errors=True)       # hub download metadata, not model content
        (stage / "REPACKAGED.txt").write_text(
            f"These files were downloaded from https://huggingface.co/{PUBLISHED_MODEL}\n"
            "They are the published ONNX conversion, not a fresh conversion produced in this run.\n")
        files = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
        if out.exists():
            if marker.exists():
                for rel in tracked_files(marker):
                    victim = out / rel
                    if victim.is_file() or victim.is_symlink():
                        victim.unlink()
                for d in sorted((p for p in out.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                    try:
                        d.rmdir()
                    except OSError:
                        pass
            elif any(out.iterdir()):
                raise SystemExit(f"output directory {out} is not empty and was not previously written by --download-published; "
                                 "choose an empty output directory so local files are not deleted")
        else:
            out.mkdir(parents=True)
        for rel in files:
            src, dst = stage / rel, out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dst)
        marker.write_text("\n".join(files) + "\n")
        if getattr(args, "zip", False):
            wanted = set(files)
            extras = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and str(p.relative_to(out)) not in wanted)
            if extras:
                raise SystemExit(f"output contains local file(s) not part of the published artifact ({', '.join(extras[:5])}); "
                                 "move them away or choose a clean output before using --zip")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, required=True, help="output directory for encoder/decoder/config files")
    ap.add_argument("--workdir", type=Path, default=Path(".unlimited-svg-build"), help="temporary exporter checkout/venv directory")
    ap.add_argument("--revision", default=UPSTREAM_REVISION, help="upstream baidu/Unlimited-SVG revision")
    ap.add_argument("--image-size", type=int, choices=[1024, 2048], default=1024, help="encoder input resolution")
    ap.add_argument("--cache-slots", type=int, default=32768, help="fixed decoder KV cache slots")
    ap.add_argument("--decoder-mode", choices=["export", "both"], default="both")
    ap.add_argument("--encoder-fp16", action="store_true", help="also emit/validate an fp16 encoder copy")
    ap.add_argument("--install-deps", action="store_true", help="create an isolated venv in workdir and install the exporter dependencies")
    ap.add_argument("--download-published", action="store_true", help="re-package the existing published ONNX artifact instead of converting")
    ap.add_argument("--skip-memory-check", action="store_true", help="run even when this machine has less than the documented 48 GiB RAM")
    ap.add_argument("--published-revision", default=None, help="revision of wesleymatosdev/Unlimited-SVG-ONNX")
    ap.add_argument("--zip", action="store_true", help="write <output>.zip and <output>.zip.sha256")
    ap.add_argument("--stored", action="store_true", help="store zip entries without deflate compression (recommended for multi-GB ONNX)")
    args = ap.parse_args()

    if not args.download_published and not args.skip_memory_check:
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
