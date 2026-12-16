"""Build a TensorRT plan on this GPU, exporting a named SAM 3 model if needed."""

import argparse
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__" and __spec__ is None:
    # Use the checkout when this file is run directly.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3_trt import MODEL_DIRS


_DEFAULT_PRECISION = "fp16"

# (minimum, preferred, maximum) for the dynamic dimensions in the tracker exports.
_PROFILES = {
    "input_boxes": ((1, 1, 4), (1, 1, 4), (1, 32, 4)),
    "input_points": ((1, 1, 1, 2), (1, 1, 1, 2), (1, 32, 32, 2)),
    "input_labels": ((1, 1, 1), (1, 1, 1), (1, 32, 32)),
}


def _convert_fp16(source, destination):
    """Produce a typed FP16 graph with the original external I/O types."""
    try:
        import onnx
        from onnxconverter_common.float16 import convert_float_to_float16
    except ModuleNotFoundError as exc:
        raise ImportError(
            "TensorRT 11+ FP16 builds require ONNX conversion tools. "
            'Run python -m pip install onnx "onnxconverter-common>=1.16" or use --precision fp32.'
        ) from exc

    model = onnx.load(source)
    # Explicit casts in SAM's attention mask and prompt branches must match
    # their FP16 consumers. Shape inference on the full graph exceeds 2 GiB.
    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                    attr.i = onnx.TensorProto.FLOAT16
    # The converter emits a separate range warning for hundreds of weights.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="the float32 number .* will be truncated",
            category=UserWarning, module=r"onnxconverter_common\.float16",
        )
        model = convert_float_to_float16(
            model, keep_io_types=True, disable_shape_infer=True,
            op_block_list=[], check_fp16_ready=False,
        )
    onnx.save(model, destination, save_as_external_data=True, location=destination.name + ".data")


def _compile(trt, source, *, fp16_flag, instances_only, fp32):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source.resolve())):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Failed to parse {source}\n{errors}")
    config = builder.create_builder_config()
    if fp16_flag:
        config.set_flag(trt.BuilderFlag.FP16)
    if fp32:
        config.clear_flag(trt.BuilderFlag.TF32)
    if instances_only:
        for i in range(network.num_outputs):
            output = network.get_output(i)
            if output.name == "semantic_seg":
                network.unmark_output(output)
                break
        else:
            raise ValueError("--instances-only requires a PCS export with semantic_seg")

    profile = None
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        if -1 not in tensor.shape:
            continue
        if tensor.name not in _PROFILES:
            raise ValueError(f"Unsupported dynamic input {tensor.name} {tensor.shape}")
        if profile is None:
            profile = builder.create_optimization_profile()
        shapes = _PROFILES[tensor.name]
        if tensor.name in ("input_points", "input_labels") and tensor.shape[1] == 1:
            # The refinement graph has one object and a variable click count.
            shapes = [tuple(n if d == -1 else d for d in tensor.shape) for n in (1, 2, 128)]
        profile.set_shape(tensor.name, *shapes)
    if profile is not None and config.add_optimization_profile(profile) < 0:
        raise RuntimeError("TensorRT rejected the tracker optimization profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build {source}")
    return plan


def _check_build(source, target, precision):
    if source.resolve() == target.resolve():
        raise ValueError("The plan and ONNX paths must differ")
    if precision not in ("fp16", "fp32"):
        raise ValueError("precision must be fp16 or fp32")
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise ImportError(
            f"Could not import TensorRT ({exc}). Install the full TensorRT Python bindings for the target GPU. "
            "For ONNX export alone, see python -m sam3_trt.export --help."
        ) from exc
    return trt


def build_engine(onnx_path, plan_path, *, precision=_DEFAULT_PRECISION, instances_only=False):
    """Compile an FP32 SAM 3 export into an FP16 (default) or FP32 plan."""
    source, target = Path(onnx_path), Path(plan_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    trt = _check_build(source, target, precision)

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        temp = Path(directory)
        fp16 = precision == "fp16"
        typed = int(trt.__version__.split(".")[0]) >= 11
        if fp16 and typed:
            print("Converting SAM 3 to FP16. Constants outside the converter range will be clipped.", flush=True)
            converted = temp / "model.onnx"
            _convert_fp16(source, converted)
            source = converted
        print(f"Building {precision.upper()} plan {target} with TensorRT {trt.__version__}", flush=True)
        engine = _compile(
            trt, source, fp16_flag=fp16 and not typed,
            instances_only=instances_only, fp32=not fp16,
        )
        partial = temp / "engine.plan"
        partial.write_bytes(memoryview(engine))
        partial.replace(target)
    return target


def build_model(mode, plan_path=None, *, precision=_DEFAULT_PRECISION, instances_only=False):
    """Reuse a named model's ONNX export or create it before building a plan."""
    if mode not in MODEL_DIRS:
        raise ValueError(f"Unknown SAM 3 model: {mode}")
    if instances_only and mode not in ("pcs", "decoder"):
        raise ValueError("--instances-only requires pcs or decoder")
    root = MODEL_DIRS[mode]
    source = root / "onnx/model.onnx"
    target = Path(plan_path) if plan_path is not None else root / "trt/model.plan"
    if source.is_file():
        print(f"Reusing {source}", flush=True)
    else:
        _check_build(source, target, precision)  # Fail before downloading weights.
        from sam3_trt.export import export_onnx

        print(f"Exporting {mode} to {source}", flush=True)
        source.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=source.parent) as directory:
            staged = Path(directory) / source.name
            try:
                export_onnx(mode, staged)
            except ImportError as exc:
                raise ImportError(
                    f'Cannot load export dependencies for {mode} ({exc}). Run python -m pip install ".[export]" '
                    f"in the SAM 3 TRT folder or copy the exported ONNX directory to {source.parent}."
                ) from exc
            # Publish the graph last so interrupted exports are never reused.
            for file in staged.parent.iterdir():
                if file != staged:
                    file.replace(source.parent / file.name)
            staged.replace(source)
    return build_engine(source, target, precision=precision, instances_only=instances_only)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help=f"Model name ({', '.join(MODEL_DIRS)}) or path to an FP32 ONNX file")
    parser.add_argument("plan", nargs="?", type=Path, help="Output .plan file (required for an ONNX path)")
    parser.add_argument(
        "--precision", choices=("fp16", "fp32"), default=_DEFAULT_PRECISION,
        help="Plan precision (default %(default)s)",
    )
    parser.add_argument("--instances-only", action="store_true", help="Omit the PCS semantic output")
    args = parser.parse_args(argv)
    if args.source not in MODEL_DIRS and args.plan is None:
        parser.error("Pass a model name or both an ONNX path and a plan path")
    build = build_model if args.source in MODEL_DIRS else build_engine
    try:
        result = build(args.source, args.plan, precision=args.precision, instances_only=args.instances_only)
    except ImportError as exc:
        parser.error(str(exc))
    print(f"Built {result}")


if __name__ == "__main__":
    main()
