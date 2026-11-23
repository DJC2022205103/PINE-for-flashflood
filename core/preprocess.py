from pathlib import Path
from typing import Dict

import numpy as np

from settings import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    RAINFALL_FILENAME,
    STATE_CHANNELS,
    STATIC_CHANNELS,
    STATIC_DATA_FILENAME,
)
from core.geospatial import NO_GRID, has_spatial_grid, read_grid_metadata
from core.dem_contract import matches_dem, REBUILD


class InputDataError(ValueError):
    pass


def prepare_feed(feed: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    prepared = {}
    for name, array in feed.items():
        if array.dtype != np.float32:
            array = array.astype(np.float32)
        prepared[name] = np.ascontiguousarray(array)
    return prepared


def parse_input_folder(folder_path: Path) -> Dict[str, np.ndarray]:
    folder = Path(folder_path)
    if not folder.exists():
        raise InputDataError(f"输入文件夹不存在：{folder}")
    if not folder.is_dir():
        raise InputDataError(f"输入路径必须是文件夹：{folder}")

    static_path = folder / STATIC_DATA_FILENAME
    rainfall_path = folder / RAINFALL_FILENAME

    missing = [str(path.name) for path in (static_path, rainfall_path) if not path.exists()]
    if missing:
        raise InputDataError(f"输入文件夹缺少必要文件：{', '.join(missing)}")

    static = np.load(static_path).astype(np.float32, copy=False)
    rainfall = np.load(rainfall_path).astype(np.float32, copy=False)
    grid_meta, grid_meta_path, has_grid_meta = read_grid_metadata(folder)
    state = np.zeros((STATE_CHANNELS, DEFAULT_HEIGHT, DEFAULT_WIDTH), dtype=np.float32)

    if static.shape != (STATIC_CHANNELS, DEFAULT_HEIGHT, DEFAULT_WIDTH):
        raise InputDataError(
            f"{STATIC_DATA_FILENAME} 形状必须为 ({STATIC_CHANNELS}, {DEFAULT_HEIGHT}, {DEFAULT_WIDTH})，当前为 {static.shape}。"
        )
    if rainfall.ndim != 3 or rainfall.shape[1:] != (DEFAULT_HEIGHT, DEFAULT_WIDTH):
        raise InputDataError(
            f"{RAINFALL_FILENAME} 形状必须为 (T, {DEFAULT_HEIGHT}, {DEFAULT_WIDTH})，当前为 {rainfall.shape}。"
        )
    if not has_spatial_grid(grid_meta, static.shape[-2:]):
        raise InputDataError(NO_GRID)
    if not matches_dem(static, grid_meta):
        raise InputDataError(REBUILD)
    if rainfall.shape[0] < 1:
        raise InputDataError(f"{RAINFALL_FILENAME} 至少需要 1 帧。")

    return {
        "input_layers": int(STATE_CHANNELS + static.shape[0] + rainfall.shape[0]),
        "state": np.ascontiguousarray(state[None, ...]),
        "static": np.ascontiguousarray(static[None, ...]),
        "rainfall": np.ascontiguousarray(rainfall),
        "rainfall_frames": rainfall.shape[0],
        "format": "folder_static_rainfall_npy",
        "folder": folder,
        "static_path": static_path,
        "rainfall_path": rainfall_path,
        "grid_meta": grid_meta,
        "grid_meta_path": grid_meta_path,
        "has_grid_meta": has_grid_meta,
        "initial_state_source": "zeros",
    }


def is_valid_input_folder(folder_path: Path) -> bool:
    folder = Path(folder_path)
    static_path = folder / STATIC_DATA_FILENAME
    rainfall_path = folder / RAINFALL_FILENAME
    if not (folder.is_dir() and static_path.exists() and rainfall_path.exists()):
        return False
    try:
        static = np.load(static_path, mmap_mode="r")
        rainfall = np.load(rainfall_path, mmap_mode="r")
        return (
            static.shape == (STATIC_CHANNELS, DEFAULT_HEIGHT, DEFAULT_WIDTH)
            and rainfall.ndim == 3
            and rainfall.shape[1:] == (DEFAULT_HEIGHT, DEFAULT_WIDTH)
            and rainfall.shape[0] >= 1
        )
    except Exception:
        return False
