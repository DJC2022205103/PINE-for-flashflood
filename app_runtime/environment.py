"""Frozen-runtime environment setup and installation validation."""

from __future__ import annotations

import os
from pathlib import Path

from app_runtime.paths import (
    BASE_DIR,
    BUNDLE_DIR,
    IS_FROZEN,
    MODELS_DIR,
)


_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_PATHS: set[str] = set()


def _path_is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _looks_like_geospatial_runtime_path(path: Path) -> bool:
    for component in path.parts:
        name = component.casefold()
        if name.startswith(("gdal", "osgeo", "qgis")):
            return True
        if name == "proj" or name.startswith(("proj-", "proj_")):
            return True
    return False


def configure_geospatial_runtime_environment() -> None:
    """Prefer bundled GDAL/PROJ/CUDA resources over conflicting host installs."""
    runtime_internal = BASE_DIR / "_internal"
    rasterio_dir = BUNDLE_DIR / "rasterio"
    rasterio_libs = BUNDLE_DIR / "rasterio.libs"
    pyproj_dir = BUNDLE_DIR / "pyproj"
    pyproj_libs = BUNDLE_DIR / "pyproj.libs"
    onnxruntime_capi = BUNDLE_DIR / "onnxruntime" / "capi"
    tensorrt_libs = BUNDLE_DIR / "tensorrt_libs"
    torch_lib = BUNDLE_DIR / "torch" / "lib"
    runtime_cuda = runtime_internal / "cuda_runtime"
    runtime_onnxruntime_capi = runtime_internal / "onnxruntime" / "capi"
    runtime_tensorrt_libs = runtime_internal / "tensorrt_libs"
    runtime_torch_lib = runtime_internal / "torch" / "lib"

    gdal_data = rasterio_dir / "gdal_data"
    proj_data = rasterio_dir / "proj_data"
    if not proj_data.exists():
        proj_data = pyproj_dir / "proj_dir" / "share" / "proj"

    if gdal_data.exists():
        os.environ["GDAL_DATA"] = str(gdal_data)
    if proj_data.exists():
        os.environ["PROJ_LIB"] = str(proj_data)
        os.environ["PROJ_DATA"] = str(proj_data)
    os.environ["PROJ_NETWORK"] = "OFF"

    allowed_roots = (BASE_DIR, BUNDLE_DIR)
    clean_path: list[str] = []
    for item in os.environ.get("PATH", "").split(os.pathsep):
        if not item:
            continue
        is_external_geo_path = _looks_like_geospatial_runtime_path(Path(item)) and not any(
            _path_is_inside(Path(item), root) for root in allowed_roots
        )
        if not is_external_geo_path:
            clean_path.append(item)
    os.environ["PATH"] = os.pathsep.join(clean_path)

    if hasattr(os, "add_dll_directory"):
        for dll_dir in (
            BUNDLE_DIR,
            rasterio_libs,
            pyproj_libs,
            onnxruntime_capi,
            tensorrt_libs,
            torch_lib,
            runtime_cuda,
            runtime_onnxruntime_capi,
            runtime_tensorrt_libs,
            runtime_torch_lib,
        ):
            if not dll_dir.exists():
                continue
            resolved = str(dll_dir.resolve())
            key = resolved.casefold()
            if key in _DLL_DIRECTORY_PATHS:
                continue
            try:
                handle = os.add_dll_directory(resolved)
            except OSError:
                continue
            _DLL_DIRECTORY_HANDLES.append(handle)
            _DLL_DIRECTORY_PATHS.add(key)


def validate_project_runtime_location() -> tuple[bool, str]:
    """Validate external assets genuinely required by a frozen executable."""
    if not IS_FROZEN:
        return True, ""

    required_paths = [MODELS_DIR / 'final.onnx']
    missing = [str(path) for path in required_paths if not path.is_file()]

    if not missing:
        return True, ""

    message = (
        "PINE.exe 必须放在完整的运行目录中。\n\n"
        f"当前 EXE 所在目录：{BASE_DIR}\n\n"
        "缺少以下运行文件或目录：\n"
        + "\n".join(f"- {path}" for path in missing)
    )
    return False, message
