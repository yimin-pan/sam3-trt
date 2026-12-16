import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sam3_trt import build, export


@pytest.mark.parametrize("tool", [build, export])
def test_run_script_directly(tool, tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run(
        [sys.executable, tool.__file__, "--help"], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert "pcs" in result.stdout


@pytest.mark.parametrize(
    "source,folder",
    [
        ("pcs", "sam3_pcs"), ("box", "sam3_tracker_box"), ("points", "sam3_tracker_points"),
        ("encoder", "sam3_encoder"), ("decoder", "sam3_decoder"), ("refine", "sam3_refine"),
    ],
)
def test_build_from_export(source, folder, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = Path("exports", folder)
    (root / "onnx").mkdir(parents=True)
    (root / "onnx/model.onnx").write_bytes(b"existing")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(export, "export_onnx", Mock(side_effect=AssertionError))
    compile_plan = Mock()
    monkeypatch.setattr(build, "build_engine", compile_plan)
    build.main([source])
    compile_plan.assert_called_once_with(
        root / "onnx/model.onnx", root / "trt/model.plan", precision="fp16", instances_only=False
    )


def test_export_once_then_reuse(trt, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = Path("exports/sam3_pcs")
    source = root / "onnx/model.onnx"

    def write(mode, path):
        assert mode == "pcs" and path != source
        path.write_bytes(b"graph")
        path.with_suffix(".onnx.data").write_bytes(b"weights")
        path.with_name("tokenizer.json").write_bytes(b"tokens")

    exporter = Mock(side_effect=write)
    monkeypatch.setattr(export, "export_onnx", exporter)
    network = trt.Builder.return_value.create_network.return_value
    network.num_outputs = 1
    network.get_output.return_value = SimpleNamespace(name="semantic_seg")
    build.main(["pcs", "custom.plan", "--precision", "fp32", "--instances-only"])
    trt.Builder.return_value.create_builder_config.return_value.clear_flag.assert_called_once_with(
        trt.BuilderFlag.TF32
    )
    assert Path("custom.plan").read_bytes() == b"serialized"
    assert source.read_bytes() == b"graph"
    assert source.with_suffix(".onnx.data").read_bytes() == b"weights"
    assert source.with_name("tokenizer.json").read_bytes() == b"tokens"
    assert build.build_model("pcs") == root / "trt/model.plan"
    exporter.assert_called_once()
    network.unmark_output.assert_called_once_with(network.get_output.return_value)


def test_export_failure_leaves_no_partial_cache(trt, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def fail(mode, path):
        path.write_bytes(b"partial")
        path.with_suffix(".onnx.data").write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(export, "export_onnx", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        build.build_model("box")
    assert not list(Path("exports/sam3_tracker_box/onnx").iterdir())
    trt.Builder.assert_not_called()


def test_missing_tensorrt_skips_export(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    monkeypatch.setattr(export, "export_onnx", Mock(side_effect=AssertionError))
    with pytest.raises(ImportError, match="TensorRT Python bindings"):
        build.build_model("pcs")
    assert not Path("exports").exists()


def test_missing_export_dependencies(trt, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(export, "export_onnx", Mock(side_effect=ModuleNotFoundError("torch")))
    with pytest.raises(SystemExit) as error:
        build.main(["pcs"])
    assert error.value.code == 2
    assert ".[export]" in capsys.readouterr().err
    trt.Builder.assert_not_called()


def test_missing_explicit_path_never_exports(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(export, "export_onnx", Mock(side_effect=AssertionError))
    with pytest.raises(FileNotFoundError):
        build.main(["pcs.onnx", "out.plan"])
    assert not Path("exports").exists()


@pytest.mark.parametrize("options", [[], ["--precision", "fp32"]])
def test_build_custom_paths(trt, tmp_path, options):
    source, target = tmp_path / "custom.onnx", tmp_path / "custom.plan"
    source.touch()
    build.main([str(source), str(target), *options])
    assert target.read_bytes() == b"serialized"
    config = trt.Builder.return_value.create_builder_config.return_value
    if options:
        config.clear_flag.assert_called_once_with(trt.BuilderFlag.TF32)
        config.set_flag.assert_not_called()
    else:
        config.set_flag.assert_called_once_with(trt.BuilderFlag.FP16)
        config.clear_flag.assert_not_called()


@pytest.fixture
def trt(monkeypatch):
    module = Mock(__version__="10.15")
    monkeypatch.setitem(sys.modules, "tensorrt", module)
    builder = module.Builder.return_value
    builder.build_serialized_network.return_value = b"serialized"
    builder.create_optimization_profile.return_value.set_shape.return_value = None
    builder.create_builder_config.return_value.add_optimization_profile.return_value = 0
    network = builder.create_network.return_value
    network.num_inputs = 0
    return module


@pytest.mark.parametrize("version", ["10", "11"])
@pytest.mark.parametrize("precision", [None, "fp16", "fp32"])
def test_precision_and_outputs(trt, monkeypatch, tmp_path, precision, version):
    trt.__version__ = version + ".0"
    source = tmp_path / "model.onnx"
    source.write_bytes(b"original")
    output = tmp_path / "trt/model.plan"
    convert = Mock(side_effect=lambda src, dst: dst.write_bytes(b"typed"))
    monkeypatch.setattr(build, "_convert_fp16", convert)
    builder = trt.Builder.return_value
    config = builder.create_builder_config.return_value
    network = builder.create_network.return_value
    network.num_outputs = 2
    outputs = [SimpleNamespace(name=name) for name in ("pred_masks", "semantic_seg")]
    network.get_output.side_effect = outputs.__getitem__
    options = {} if precision is None else {"precision": precision}
    build.build_engine(source, output, instances_only=True, **options)
    assert output.read_bytes() == b"serialized"
    assert source.read_bytes() == b"original"
    network.unmark_output.assert_called_once_with(outputs[1])
    assert convert.called == (precision != "fp32" and version == "11")
    assert config.set_flag.called == (precision != "fp32" and version == "10")
    assert config.clear_flag.called == (precision == "fp32")


def test_missing_conversion_tools(trt, monkeypatch, tmp_path):
    trt.__version__ = "11.0"
    monkeypatch.setitem(sys.modules, "onnx", None)
    source, output = tmp_path / "model.onnx", tmp_path / "model.plan"
    source.touch()
    with pytest.raises(ImportError, match="onnxconverter-common.*--precision fp32"):
        build.build_engine(source, output)
    assert not output.exists()
    build.build_engine(source, output, precision="fp32")
    assert output.read_bytes() == b"serialized"


def test_failed_parse_preserves_existing_plan(trt, tmp_path):
    parser = trt.OnnxParser.return_value
    parser.parse_from_file.return_value = False
    parser.num_errors = 1
    parser.get_error.return_value = "unsupported node"
    source = tmp_path / "model.onnx"
    source.touch()
    target = tmp_path / "model.plan"
    target.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="unsupported node"):
        build.build_engine(source, target)
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("names", [("input_boxes",), ("input_points", "input_labels")])
def test_dynamic_tracker_profiles(trt, tmp_path, names):
    builder = trt.Builder.return_value
    network = builder.create_network.return_value
    tensors = [SimpleNamespace(name=name, shape=(1, -1)) for name in names]
    network.num_inputs = len(tensors)
    network.get_input.side_effect = tensors.__getitem__
    source = tmp_path / "model.onnx"
    source.touch()
    build.build_engine(source, tmp_path / "model.plan")
    profile = builder.create_optimization_profile.return_value
    for name in names:
        profile.set_shape.assert_any_call(name, *build._PROFILES[name])
    builder.create_builder_config.return_value.add_optimization_profile.assert_called_once_with(profile)


def test_typed_conversion_preserves_float_and_integer_io(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxconverter_common")
    from onnx import TensorProto, helper

    source, target = tmp_path / "input.onnx", tmp_path / "half.onnx"
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["pixels", "mask"], ["result"]),
        ],
        "sam_inputs",
        [
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1]),
        ],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1])],
    )
    onnx.save(helper.make_model(graph), source)
    build._convert_fp16(source, target)
    model = onnx.load(target)
    onnx.checker.check_model(model, full_check=True)
    assert [v.type.tensor_type.elem_type for v in model.graph.input] == [TensorProto.INT64, TensorProto.FLOAT]
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert any(n.op_type == "Cast" and n.attribute[0].i == TensorProto.FLOAT16 for n in model.graph.node)


def test_refinement_profile_keeps_single_object_and_128_clicks(trt, tmp_path):
    builder = trt.Builder.return_value
    network = builder.create_network.return_value
    tensors = [
        SimpleNamespace(name="input_points", shape=(1, 1, -1, 2)),
        SimpleNamespace(name="input_labels", shape=(1, 1, -1)),
    ]
    network.num_inputs = len(tensors)
    network.get_input.side_effect = tensors.__getitem__
    source = tmp_path / "refine.onnx"
    source.touch()
    build.build_engine(source, tmp_path / "refine.plan")
    profile = builder.create_optimization_profile.return_value
    profile.set_shape.assert_any_call("input_points", (1, 1, 1, 2), (1, 1, 2, 2), (1, 1, 128, 2))
    profile.set_shape.assert_any_call("input_labels", (1, 1, 1), (1, 1, 2), (1, 1, 128))
