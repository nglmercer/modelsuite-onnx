# Hy-MT3-1.8B -> ONNX

[tencent/Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B) is an Apache-2.0 dense causal LM
(`hunyuan_v1_dense`). The generic Hugging Face adapter supports it as one prefill+decode graph with explicit
KV-cache inputs/outputs. The exported artifact carries the tokenizer, generation config and standalone
`chat_template.jinja` as assets.

## Convert

```sh
pip install -e '.[onnx,torch,hf,fp16]' --extra-index-url https://download.pytorch.org/whl/cpu
# transformers>=5.6 is required for HunYuanDenseV1ForCausalLM; current releases satisfy this.

modelsuite convert tencent/Hy-MT3-1.8B \
  --config recipes/hy-mt3-1.8b.yaml \
  -o artifacts/Hy-MT3-1.8B-onnx
```

The pinned recipe uses revision `3e6f986e50bc409f31168973183bf653b236174d`, validates numerical parity,
dynamic shapes, 8-step cache reuse and greedy decoding, builds an fp16-weights variant, and writes:

- `artifacts/Hy-MT3-1.8B-onnx/` — self-describing artifact with `manifest.json`, tokenizer assets, validation reports;
- `artifacts/Hy-MT3-1.8B-onnx.zip` — portable archive (the resumable `job/` directory is excluded);
- `artifacts/Hy-MT3-1.8B-onnx.zip.sha256` — archive checksum.

Expected sizes are large because the artifact keeps both the validated fp32 baseline and the fp16-weights deployment variant:
roughly 7 GiB + 3.5 GiB before tokenizer/reports. RAM use is dominated by the fp32 export/validation; 24-32 GiB is
the practical minimum. Use `--no-validate` only for a smoke export; that defeats the purpose of the validated artifact.

## Hugging Face upload

With a write token in `HF_TOKEN`:

```sh
modelsuite publish artifacts/Hy-MT3-1.8B-onnx <your-user>/Hy-MT3-1.8B-ONNX
```

or use the upstream CLI directly:

```sh
hf upload <your-user>/Hy-MT3-1.8B-ONNX artifacts/Hy-MT3-1.8B-onnx --repo-type model
```

Both weights and scripts are permissively licensed, but keep the upstream Apache-2.0 license notice in the target repo.
