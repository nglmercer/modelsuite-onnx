"""Custom quantization for MoE weights selected with Gather."""
from __future__ import annotations

import json

import numpy as np
import pytest

from modelsuite.cli.main import EXIT_OK, main
from modelsuite.optimization.moe_quant import quantize_moe_gather_int8


def _tiny_moe_model(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weights = np.array(
        [
            [[0.1, -0.2, 0.3, 0.4], [0.5, -0.6, 0.7, -0.8]],
            [[-0.9, 0.8, -0.7, 0.6], [0.4, 0.3, -0.2, 0.1]],
        ],
        dtype=np.float16,
    )
    gather = helper.make_node("Gather", ["layers.1.moe.w13", "indices"], ["gathered"], name="/layers.1/moe/Gather", axis=0)
    identity = helper.make_node("Identity", ["gathered"], ["out"], name="out")
    graph = helper.make_graph(
        [gather, identity],
        "tiny-moe",
        [helper.make_tensor_value_info("indices", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 2, 4])],
        [numpy_helper.from_array(weights, "layers.1.moe.w13")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)
    return weights


def test_moe_gather_int8_quantizes_after_gather_and_preserves_output(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx
    import onnxruntime as ort

    src = tmp_path / "moe.onnx"
    weights = _tiny_moe_model(src)
    dst = tmp_path / "moe-int8.onnx"
    result = quantize_moe_gather_int8(src, dst, check=True)

    assert result.tensors_quantized == 1 and result.gather_consumers == 1
    assert dst.is_file() and (tmp_path / "moe-int8.onnx.data").is_file()

    model = onnx.load(dst, load_external_data=False)
    kinds = [n.op_type for n in model.graph.node]
    assert kinds == ["Gather", "DequantizeLinear", "Cast", "Identity"]
    initializer_types = {i.name: i.data_type for i in model.graph.initializer}
    assert initializer_types["layers.1.moe.w13_moe_i8"] == onnx.TensorProto.INT8
    assert "layers.1.moe.w13" not in initializer_types

    feed = {"indices": np.array([1], dtype=np.int64)}
    expected = weights[1][None].astype(np.float32)
    got = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"]).run(["out"], feed)[0].astype(np.float32)
    rel = np.sqrt(np.mean((got - expected) ** 2) / np.mean(expected**2))
    assert got.shape == expected.shape and rel < 0.02

    first_size = (tmp_path / "moe-int8.onnx.data").stat().st_size
    quantize_moe_gather_int8(src, dst, check=True)
    assert (tmp_path / "moe-int8.onnx.data").stat().st_size == first_size


def test_quantize_moe_cli_json(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    src = tmp_path / "moe.onnx"
    _tiny_moe_model(src)
    dst = tmp_path / "out" / "moe-int8.onnx"

    code = main(["quantize-moe", str(src), "-o", str(dst), "--check", "--json", "-q"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert code == EXIT_OK
    assert data["checked"] is True and data["tensors_quantized"] == 1
    assert data["quantized_target_bytes"] < data["original_target_bytes"]


def test_moe_quantize_supports_long_output_names(tmp_path):
    pytest.importorskip("onnxruntime")
    src = tmp_path / "moe.onnx"
    _tiny_moe_model(src)
    dst = tmp_path / (("x" * 245) + ".onnx")
    quantize_moe_gather_int8(src, dst, check=True)
    assert dst.is_file() and (tmp_path / (dst.name + ".data")).is_file()


def test_moe_quantize_rejects_directory_output_without_moving_it(tmp_path):
    pytest.importorskip("onnx")
    src = tmp_path / "moe.onnx"
    _tiny_moe_model(src)
    dst = tmp_path / "existing.onnx"
    dst.mkdir()
    with pytest.raises(Exception, match="non-file output path"):
        quantize_moe_gather_int8(src, dst)
    assert dst.is_dir()
    assert not list(tmp_path.glob("*.bak-*"))
