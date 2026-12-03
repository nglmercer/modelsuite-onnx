"""ONNX Runtime MatMulNBits weight-only quantization."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..core.errors import ModelSuiteError


@dataclass
class WeightQuantizationResult:
    output: Path
    input_bytes: int
    output_bytes: int
    bits: int
    block_size: int
    symmetric: bool

    @property
    def compression_ratio(self) -> float:
        return self.input_bytes / max(self.output_bytes, 1)


def _tree_bytes(path: Path) -> int:
    """Size of an ONNX file plus external data files referenced by its initializers."""
    total = path.stat().st_size
    try:
        import onnx
        model = onnx.load(str(path), load_external_data=False)
    except Exception:
        return total + sum(p.stat().st_size for p in path.parent.glob(path.name + ".*") if p.is_file())
    locations = set()
    for init in model.graph.initializer:
        if init.data_location != onnx.TensorProto.EXTERNAL:
            continue
        for entry in init.external_data:
            if entry.key == "location" and entry.value:
                locations.add(entry.value)
    for location in locations:
        candidate = (path.parent / location).resolve()
        try:
            candidate.relative_to(path.parent.resolve())
        except ValueError:
            continue
        if candidate.is_file():
            total += candidate.stat().st_size
    return total


def _external_files(model_path: Path) -> set[Path]:
    import onnx
    try:
        model = onnx.load(str(model_path), load_external_data=False)
    except Exception:
        return set()
    out = set()
    for init in model.graph.initializer:
        if init.data_location != onnx.TensorProto.EXTERNAL:
            continue
        for entry in init.external_data:
            if entry.key == "location" and entry.value:
                out.add((model_path.parent / entry.value).resolve())
    return out


def _count_quantized_ops(graph) -> int:
    import onnx
    total = sum(n.op_type in {"MatMulNBits", "GatherBlockQuantized"} for n in graph.node)
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                total += _count_quantized_ops(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                total += sum(_count_quantized_ops(g) for g in attr.graphs)
    return total


def quantize_matmul_weights(
    source: str | Path,
    output: str | Path,
    *,
    bits: int = 8,
    block_size: int = 128,
    symmetric: bool = True,
    check: bool = False,
) -> WeightQuantizationResult:
    """Quantize static ``MatMul`` weights with ONNX Runtime's MatMulNBits quantizer.

    This is appropriate for conventional dense ONNX graphs. It intentionally does not
    handle dynamically gathered MoE expert tensors; use ``modelsuite quantize-moe`` for
    those weights.
    """
    if bits not in (4, 8):
        raise ModelSuiteError("bits must be 4 or 8")
    if block_size < 16:
        raise ModelSuiteError("block_size must be at least 16")
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    except ImportError as exc:
        raise ModelSuiteError("onnxruntime quantization is not installed (pip install 'modelsuite[onnx]')") from exc

    src, dst = Path(source), Path(output)
    if not src.is_file():
        raise ModelSuiteError(f"ONNX model not found: {src}")
    if dst.suffix != ".onnx":
        raise ModelSuiteError("output must be an .onnx path")
    if src.resolve() == dst.resolve():
        raise ModelSuiteError("output must differ from input; refusing to overwrite the source model")
    dst.parent.mkdir(parents=True, exist_ok=True)
    external_target = (dst.parent / (dst.name + ".data")).resolve()
    if external_target in _external_files(src):
        raise ModelSuiteError(f"output external data {external_target} is used by the input model; choose another output name or directory")
    input_bytes = _tree_bytes(src)
    try:
        import onnx
        input_quantized_ops = _count_quantized_ops(onnx.load(str(src), load_external_data=False).graph)
    except Exception:
        input_quantized_ops = 0
    config = DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=symmetric, bits=bits)
    quantizer = MatMulNBitsQuantizer(str(src), algo_config=config)
    quantizer.process()
    tmp = dst.with_name(dst.name + f".tmp-{os.getpid()}.onnx")
    tmp_data = tmp.parent / (tmp.name + ".data")
    for stale in (tmp, tmp_data):
        if stale.exists():
            stale.unlink()
    try:
        quantizer.model.save_model_to_file(str(tmp), use_external_data_format=True)
        try:
            import onnx
            quantized_model = onnx.load(str(tmp), load_external_data=False)
            quantized_ops = _count_quantized_ops(quantized_model.graph)
        except Exception:
            quantized_ops = 0
        if quantized_ops <= input_quantized_ops:
            raise ModelSuiteError("no additional MatMul weights were quantized; this command does not rewrite Gemm-only graphs")

        if check:
            import onnxruntime as ort
            try:
                ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise ModelSuiteError(f"quantized model failed ONNX Runtime load check: {exc}") from exc

        for stale in (dst, dst.parent / (dst.name + ".data")):
            if stale.exists():
                stale.unlink()
        os.replace(tmp, dst)
        if tmp_data.exists():
            os.replace(tmp_data, dst.parent / (dst.name + ".data"))
    finally:
        for stale in (tmp, tmp_data):
            if stale.exists():
                stale.unlink()
    output_bytes = _tree_bytes(dst)

    return WeightQuantizationResult(dst, input_bytes, output_bytes, bits, block_size, symmetric)
