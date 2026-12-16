"""Keep GPU dependencies in sync for native builds, editable installs and wheels."""

import os
import platform
import sys
from functools import wraps
from inspect import signature

from scikit_build_core import build
from scikit_build_core.build import build_sdist, get_requires_for_build_sdist


def _desktop_build(settings):
    # Only Linux x86-64 uses NVIDIA wheels. Jetson uses JetPack, and
    # Python-only exports (-Cwheel.cmake=false) need no SDK.
    cmake = settings.get("skbuild.wheel.cmake", settings.get("wheel.cmake", "true"))
    return (
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and str(os.getenv("SKBUILD_WHEEL_CMAKE", cmake)).lower() not in {"0", "false", "off", "no"}
    )


def _configure(hook):
    @wraps(hook)
    def configured(*args, **kwargs):
        call = signature(hook).bind(*args, **kwargs)
        settings = dict(call.arguments.get("config_settings") or {})
        settings["sam3._desktop-build"] = _desktop_build(settings)
        call.arguments["config_settings"] = settings
        return hook(*call.args, **call.kwargs)

    return configured


get_requires_for_build_wheel = _configure(build.get_requires_for_build_wheel)
prepare_metadata_for_build_wheel = _configure(build.prepare_metadata_for_build_wheel)
build_wheel = _configure(build.build_wheel)
get_requires_for_build_editable = _configure(build.get_requires_for_build_editable)
prepare_metadata_for_build_editable = _configure(build.prepare_metadata_for_build_editable)
build_editable = _configure(build.build_editable)


def dynamic_metadata(settings, project):
    return {"dependencies": settings["gpu"] if settings["managed"] else []}


def dynamic_wheel(settings):
    return {"dependencies": True}
