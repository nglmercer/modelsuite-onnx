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

## INT8 weight-only quantization

The decoder is MoE: most of its weights live in rank-3 expert tensors selected dynamically with `Gather`. Standard
`MatMulNBits` quantization therefore leaves those tensors in fp16. Use the two dedicated commands together:

```sh
modelsuite quantize-weights \
  artifacts/Unlimited-SVG-ONNX/encoder/unlsvg-encoder-fp32.onnx \
  -o artifacts/Unlimited-SVG-ONNX-int8/encoder/unlsvg-encoder-int8.onnx \
  --bits 8 --check

modelsuite quantize-moe \
  artifacts/Unlimited-SVG-ONNX/decoder/unlsvg-decoder-fp16.onnx \
  -o artifacts/Unlimited-SVG-ONNX-int8/decoder/unlsvg-decoder-moe-int8.onnx \
  --check
```

`quantize-moe` gathers the packed int8 expert first and dequantizes only the selected expert rows, avoiding a runtime
copy of every expert in fp16. On the published conversion this reduces the encoder from about 1.53 GiB to 427 MiB and
the decoder output total from about 5.5 GiB to 3.2 GiB. The decoder rewrite used 22 expert tensors and 132 Gather
consumers in validation. In a deterministic CPU smoke input the int8 encoder output had cosine similarity 0.99785
against fp32 and the int8 decoder logits had cosine similarity 0.99741 against fp16 with the same top-1 token. Conversion
is CPU post-processing: peak RAM was about 3.3 GiB for the encoder and 14.0 GiB for the decoder including the ONNX
Runtime load check, so a 16 GiB machine is close but sufficient; omit `--check` for lower peak memory.

INT4 is exposed through `quantize-weights --bits 4` for dense graphs, but the MoE decoder command intentionally supports
only int8: experiments with int4 expert weights fit in memory yet caused large logit error and changed predicted tokens.
`quantize-weights` targets `MatMul` weights and now fails explicitly if a graph is Gemm-only instead of pretending that
an unquantized copy is a successful quantization.

## Upload

The recipe output is not a modelsuite artifact manifest, so use the official Hugging Face CLI:

```sh
hf upload <your-user>/Unlimited-SVG-ONNX artifacts/Unlimited-SVG-ONNX --repo-type model
```

or upload the generated zip manually. Uploading the directory is usually better: the decoder is split into external
files that ONNX Runtime can download independently, while a multi-GiB zip forces one large download.
