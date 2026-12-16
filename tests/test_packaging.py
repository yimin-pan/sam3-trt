"""Check pip's build requirements and runtime metadata without compiling CUDA."""

import platform
from email.parser import Parser
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytest.importorskip("scikit_build_core", minversion="1.2")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "machine,flags,env,managed",
    [
        ("x86_64", {}, {}, True),
        ("aarch64", {}, {}, False),
        ("x86_64", {}, {"CUDAToolkit_ROOT": "/opt/cuda", "TENSORRT_ROOT": "/opt/trt"}, True),
        ("x86_64", {"wheel.cmake": "false"}, {}, False),
        ("x86_64", {"skbuild.wheel.cmake": "false"}, {}, False),
        ("x86_64", {}, {"SKBUILD_WHEEL_CMAKE": "OFF"}, False),
    ],
)
def test_sdk_selection(machine, flags, env, managed, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "cmake"))
    import sam3_build

    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(sam3_build.sys, "platform", "linux")
    monkeypatch.delenv("SKBUILD_WHEEL_CMAKE", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    build = sam3_build.get_requires_for_build_wheel(flags)
    assert any(dep.startswith("cuda-toolkit") for dep in build) == managed
    assert not any(dep.startswith("tensorrt") for dep in build)

    dist = sam3_build.prepare_metadata_for_build_wheel(str(tmp_path), flags)
    metadata = Parser().parsestr((tmp_path / dist / "METADATA").read_text())
    assert set(metadata.get_all("Provides-Extra")) == {"demo", "export"}
    deps = [Requirement(dep) for dep in metadata.get_all("Requires-Dist")]
    runtime = {"numpy", "tokenizers"}
    if managed:
        runtime.update({"nvidia-cuda-runtime", "tensorrt-cu13"})

    def packages(extra):
        env = {"extra": extra, "platform_machine": machine}
        return {dep.name for dep in deps if not dep.marker or dep.marker.evaluate(env)}

    assert packages("") == runtime
    assert packages("demo") - runtime == ({"opencv-python"} if machine == "x86_64" else set())
    assert {"onnx", "onnxconverter-common", "torch"} <= packages("export") - runtime
