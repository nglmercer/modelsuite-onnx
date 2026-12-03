"""Weight-only quantization for dynamically gathered MoE expert weights.

Standard ONNX weight-only quantizers rewrite static ``MatMul`` weights. Mixture-of-experts
models often store all experts in rank-3 initializers and select experts with ``Gather``;
those initializers need a different rewrite: gather quantized experts first, then dequantize
only the selected expert rows.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.errors import ModelSuiteError

DEFAULT_MOE_PATTERN = r"^layers\.\d+\.moe\.w(?:13|2)$"


@dataclass
class MoEQuantizationResult:
    output: Path
    external_data: Path
    tensors_quantized: int
    gather_consumers: int
    original_target_bytes: int
    quantized_target_bytes: int
    output_bytes: int

    @property
    def compression_ratio(self) -> float:
        return self.original_target_bytes / max(self.quantized_target_bytes, 1)


def _dtype_name(dtype: int) -> str:
    import onnx

    try:
        return onnx.TensorProto.DataType.Name(dtype)
    except Exception:
        return str(dtype)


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
                candidate = (model_path.parent / entry.value).resolve()
                out.add(candidate)
    return out


def _tensor_rank(model, name: str) -> int | None:
    import onnx

    for init in model.graph.initializer:
        if init.name == name:
            return len(init.dims)
    for infos in (model.graph.input, model.graph.value_info, model.graph.output):
        for info in infos:
            if info.name == name and info.type.HasField("tensor_type"):
                return len(info.type.tensor_type.shape.dim)
    return None


def _attribute_int(node, name: str, default: int) -> int:
    import onnx

    for attr in node.attribute:
        if attr.name == name:
            return int(onnx.helper.get_attribute_value(attr))
    return default


def quantize_moe_gather_int8(
    source: str | Path,
    output: str | Path,
    *,
    pattern: str = DEFAULT_MOE_PATTERN,
    check: bool = False,
) -> MoEQuantizationResult:
    """Quantize rank-3 ``[expert, channel, input]`` initializers consumed by ``Gather``.

    The default pattern matches the Unlimited-SVG/Deepseek-style expert names. Scales are
    per output channel (axis 1 of the ungathered tensor). ``DequantizeLinear`` is inserted
    after every ``Gather`` so runtime memory stays close to the packed size instead of
    materializing every expert in floating point.
    """
    try:
        import onnx
        from onnx import helper, numpy_helper
    except ImportError as exc:
        raise ModelSuiteError("onnx is not installed (pip install 'modelsuite[onnx]')") from exc

    src, dst = Path(source), Path(output)
    if not src.is_file():
        raise ModelSuiteError(f"ONNX model not found: {src}")
    if dst.suffix != ".onnx":
        raise ModelSuiteError("output must be an .onnx path")
    if src.resolve() == dst.resolve():
        raise ModelSuiteError("output must differ from input; refusing to overwrite the source model")
    dst.parent.mkdir(parents=True, exist_ok=True)
    external_name = dst.name + ".data"
    external_target = (dst.parent / external_name).resolve()
    if external_target in _external_files(src):
        raise ModelSuiteError(f"output external data {external_target} is used by the input model; choose another output name or directory")
    try:
        metadata_model = onnx.load(str(src), load_external_data=False)
        metadata_model = onnx.shape_inference.infer_shapes(metadata_model)
    except Exception:
        metadata_model = onnx.load(str(src), load_external_data=False)
    ranks = {}
    for infos in (metadata_model.graph.input, metadata_model.graph.value_info, metadata_model.graph.output):
        for info in infos:
            if info.type.HasField("tensor_type"):
                ranks[info.name] = len(info.type.tensor_type.shape.dim)
    del metadata_model
    model = onnx.load(str(src))
    regex = re.compile(pattern)
    targets = [init for init in model.graph.initializer if regex.match(init.name)]
    if not targets:
        raise ModelSuiteError(f"no initializers match MoE pattern {pattern!r}")

    new_initializers = []
    aux_nodes: dict[int, list] = {}
    remove = set()
    original_bytes = 0
    quantized_bytes = 0
    gather_count = 0

    for init in targets:
        if init.data_type not in (onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT):
            raise ModelSuiteError(f"{init.name}: expected FLOAT16/FLOAT expert weights, got {_dtype_name(init.data_type)}")
        arr = numpy_helper.to_array(init)
        if arr.ndim != 3:
            raise ModelSuiteError(f"{init.name}: expected rank-3 [experts, channels, input], got shape {arr.shape}")
        original_dtype = init.data_type
        original_bytes += arr.nbytes

        f32 = arr.astype(np.float32)
        scale = np.max(np.abs(f32), axis=(0, 2)) / 127.0
        scale = np.maximum(scale, 1e-8).astype(np.float32)
        q = np.rint(f32 / scale[None, :, None]).clip(-127, 127).astype(np.int8)
        del arr, f32
        quantized_bytes += q.nbytes + scale.nbytes + q.shape[1]

        qname = init.name + "_moe_i8"
        sname = init.name + "_moe_i8_scale"
        zname = init.name + "_moe_i8_zero"
        new_initializers.extend([
            numpy_helper.from_array(q, qname),
            numpy_helper.from_array(scale, sname),
            numpy_helper.from_array(np.zeros(q.shape[1], dtype=np.int8), zname),
        ])

        consumers = []
        for node_index, node in enumerate(model.graph.node):
            if init.name in node.input:
                if node.op_type != "Gather" or _attribute_int(node, "axis", 0) != 0:
                    raise ModelSuiteError(f"{init.name}: expected only axis-0 Gather consumers, got {node.op_type} {node.name}")
                consumers.append((node_index, node))
                for pos, value in enumerate(node.input):
                    if value == init.name:
                        node.input[pos] = qname
        if not consumers:
            raise ModelSuiteError(f"{init.name}: matched initializer has no Gather consumer")

        for node_index, node in consumers:
            original_output = node.output[0]
            gathered_q = original_output + "_moe_gathered_i8"
            dequantized32 = original_output + "_moe_dequantized_f32"
            indices_rank = ranks.get(node.input[1])
            if indices_rank is None:
                indices_rank = _tensor_rank(model, node.input[1])
            # Gathering axis 0 removes the expert dimension. Unlimited-SVG uses rank-1 indices,
            # yielding [selection, channel, input]; scalar indices yield [channel, input].
            if indices_rank is None:
                raise ModelSuiteError(f"{init.name}: cannot infer the rank of Gather indices {node.input[1]!r}; annotate intermediate shapes or simplify the graph")
            output_rank = 2 + indices_rank
            channel_axis = output_rank - 2
            node.output[0] = gathered_q
            stem = "/modelsuite_moe_int8/" + init.name.replace(".", "_") + "/" + node.name.strip("/").replace("/", "_")
            cast_type = onnx.TensorProto.FLOAT16 if original_dtype == onnx.TensorProto.FLOAT16 else onnx.TensorProto.FLOAT
            aux_nodes[node_index] = [
                helper.make_node("DequantizeLinear", [gathered_q, sname, zname], [dequantized32], name=stem + "/DequantizeLinear", axis=channel_axis),
                helper.make_node("Cast", [dequantized32], [original_output], name=stem + "/Cast", to=cast_type),
            ]
            gather_count += 1
        remove.add(init.name)

    nodes = list(model.graph.node)
    del model.graph.node[:]
    for node_index, node in enumerate(nodes):
        model.graph.node.add().CopyFrom(node)
        for aux in aux_nodes.get(node_index, []):
            model.graph.node.add().CopyFrom(aux)

    initializers = list(model.graph.initializer)
    del model.graph.initializer[:]
    for init in initializers:
        if init.name not in remove:
            model.graph.initializer.add().CopyFrom(init)
    for init in new_initializers:
        model.graph.initializer.add().CopyFrom(init)

    tmpdir = Path(tempfile.mkdtemp(prefix=dst.name + ".tmp-", dir=dst.parent))
    tmp = tmpdir / dst.name
    tmp_data = tmpdir / external_name
    try:
        onnx.save_model(model, str(tmp), save_as_external_data=True, all_tensors_to_one_file=True, location=external_name, size_threshold=0)

        if check:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ModelSuiteError("onnxruntime is required for --check (pip install 'modelsuite[onnx]')") from exc
            try:
                ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise ModelSuiteError(f"quantized model failed ONNX Runtime load check: {exc}") from exc

        for stale in (dst, dst.parent / external_name):
            if stale.exists():
                stale.unlink()
        os.replace(tmp, dst)
        if tmp_data.exists():
            os.replace(tmp_data, dst.parent / external_name)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    external = dst.parent / external_name
    output_bytes = dst.stat().st_size + (external.stat().st_size if external.exists() else 0)

    return MoEQuantizationResult(
        output=dst,
        external_data=external,
        tensors_quantized=len(targets),
        gather_consumers=gather_count,
        original_target_bytes=original_bytes,
        quantized_target_bytes=quantized_bytes,
        output_bytes=output_bytes,
    )
