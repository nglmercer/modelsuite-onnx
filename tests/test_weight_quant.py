"""Dense MatMulNBits quantization command."""
from __future__ import annotations

import json

import numpy as np
import pytest

from modelsuite.cli.main import EXIT_OK, main
from modelsuite.optimization.weight_quant import quantize_matmul_weights


def _tiny_dense_model(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weights = np.random.default_rng(0).standard_normal((128, 128)).astype(np.float32)
    node = helper.make_node("MatMul", ["x", "w"], ["y"], name="matmul")
    graph = helper.make_graph(
        [node],
        "dense",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 128])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 128])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def test_quantize_matmul_weights_writes_loadable_matmulnbits(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx

    src = tmp_path / "dense.onnx"
    _tiny_dense_model(src)
    dst = tmp_path / "dense-int8.onnx"
    result = quantize_matmul_weights(src, dst, bits=8, check=True)

    assert dst.is_file() and (tmp_path / "dense-int8.onnx.data").is_file()
    assert result.output_bytes < result.input_bytes
    model = onnx.load(dst, load_external_data=False)
    assert [n.op_type for n in model.graph.node] == ["MatMulNBits"]


def test_quantize_weights_cli_json(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    src = tmp_path / "dense.onnx"
    _tiny_dense_model(src)
    dst = tmp_path / "out" / "dense-int8.onnx"

    code = main(["quantize-weights", str(src), "-o", str(dst), "--bits", "8", "--check", "--json", "-q"])
    data = json.loads(capsys.readouterr().out)
    assert code == EXIT_OK and data["checked"] is True and data["bits"] == 8
    assert data["output_bytes"] < data["input_bytes"]


def test_quantize_weights_errors_when_no_weight_is_quantized(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from modelsuite.core.errors import ModelSuiteError
    from modelsuite.optimization.weight_quant import quantize_matmul_weights

    weights = np.ones((128, 128), dtype=np.float32)
    node = helper.make_node("Gemm", ["x", "w"], ["y"], alpha=1.0, beta=0.0)
    graph = helper.make_graph(
        [node], "gemm", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 128])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 128])], [numpy_helper.from_array(weights, "w")]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    src = tmp_path / "gemm.onnx"
    onnx.save(model, src)

    with pytest.raises(ModelSuiteError, match="no additional MatMul weights"):
        quantize_matmul_weights(src, tmp_path / "gemm-int8.onnx", bits=8)
    assert not (tmp_path / "gemm-int8.onnx").exists()
