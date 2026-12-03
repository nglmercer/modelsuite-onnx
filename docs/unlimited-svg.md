# Unlimited-SVG -> ONNX

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) is MIT-licensed, but it is **not** a plain
Transformers causal LM: it combines a SAM/CLIP vision encoder, a projector, and a custom Deepseek-V2 MoE language
decoder behind `trust_remote_code`. A generic text-only export would drop the image path or bake in MoE routing, so
`modelsuite analyze` intentionally reports it as unsupported by the generic adapter.

A validated two-graph conversion does exist and is reproducible:

1. vision encoder: `pixels -> vision_embeds`;
2. language decoder: one-token prefill/decode graph with fixed KV-cache slots.

## Convert with the parity-gated recipe

```sh
pip install -e '.[onnx,torch,hf]' --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/convert_unlimited_svg.py \
  --install-deps \
  -o artifacts/Unlimited-SVG-ONNX \
  --zip --stored
```

The wrapper clones the MIT-licensed exporter at
[wesleymatosdev/unlimited-svg-web](https://github.com/wesleymatosdev/unlimited-svg-web), pinned to commit
`2c29524bd1237a1655c275ea4fa5452f87ff5eac`, downloads the pinned upstream checkpoint, runs its hard-gated encoder and
decoder validation/export scripts, copies licenses/tokenizer/config files, and writes a zip plus `.sha256` sidecar.

Hardware reality: the upstream checkpoint is 6.3 GiB and the validated decoder export is documented for about **48 GiB
RAM**. It does not fit a 32 GiB VM. `--image-size 2048` increases encoder memory/compute further. This is a heavyweight
conversion job, not a laptop-scale smoke test.

## Repackage the existing public conversion

When the goal is redistribution rather than a fresh conversion, the same script can download the already-published,
parity-gated artifact and zip it without needing 48 GiB RAM:

```sh
python scripts/convert_unlimited_svg.py \
  --download-published \
  -o artifacts/Unlimited-SVG-ONNX \
  --zip --stored
```

That mode writes `REPACKAGED.txt` so provenance is explicit. Preserve `LICENSE` / license notices and attribute both
Baidu (upstream MIT model) and the exporter author.

## Upload

The recipe output is not a modelsuite artifact manifest, so use the official Hugging Face CLI:

```sh
hf upload <your-user>/Unlimited-SVG-ONNX artifacts/Unlimited-SVG-ONNX --repo-type model
```

or upload the generated zip manually. Uploading the directory is usually better: the decoder is split into external
files that ONNX Runtime can download independently, while a multi-GiB zip forces one large download.
