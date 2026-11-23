# -*- coding: utf-8 -*-
"""
services/static_generation.py

功能：
1. 写死中心经纬度；
2. 使用 EPSG:32649，生成 1000×1000、30 m 网格；
3. 从 local_dataset/dem_all 读取 DEM；
4. 从 local_dataset/remote_sensing 读取 LAI、sand、clay、som；
5. 基于 DEM 计算地形变量；
6. 生成 static_data.npy，shape = (13, 1000, 1000)；
7. 所有 NaN/Inf 自动补 0；
8. 输出到脚本顶部 OUTPUT_DIR 指定的目录。

static_data 通道顺序：
0  dem / 8500
1  lai / 20
2  sand / 100
3  clay / 100
4  som / 100
5  slope_rad_norm
6  flow_acc_log_norm
7  sin_aspect_norm
8  cos_aspect_norm
9  streams_mask
10 hand_norm
11 dist_to_stream_norm
12 twi_norm
"""

import contextlib
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.merge import merge as rio_merge
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, transform_bounds


# ============================================================
# 1. 参数区
# ============================================================

# # 陕西宝鸡 2024-7-16
# CENTER_LON = 106.948
# CENTER_LAT = 34.055

# # 甘肃榆中 2025-7-8
# CENTER_LON = 104.057
# CENTER_LAT = 35.806

# # 四川汶川 2023-6-27
# CENTER_LON = 103.467
# CENTER_LAT = 31.455

# # 广东梅州 2024-6-16
# CENTER_LON = 116.062
# CENTER_LAT = 24.746

# # 四川康定 2024-8-3
# CENTER_LON = 102.052
# CENTER_LAT = 30.054

# # 山东大汶河 2025-7-21
# CENTER_LON = 117.39
# CENTER_LAT = 36.355

# # 湖北宣恩 2026-5-18
# CENTER_LON = 109.697
# CENTER_LAT = 29.815

# 湖南石门 2026-5-17 8:00
CENTER_LON = 110.718
CENTER_LAT = 29.979


TARGET_CRS = "EPSG:32649"
ROW_WINDOW = 1000
COL_WINDOW = 1000
PIXEL_SIZE = 30.0

river_dens_alpha = 0.05

OUTPUT_DTYPE = "float32"
SRC_FALLBACK_NODATA = -32768
OUTPUT_RESAMPLING = Resampling.bilinear

SLOPE_RAD_MAX = 1.57
FLOW_ACC_LOG_MAX = 14.0
HAND_MAX_M = 3000.0
DIST_MAX_M = 5000.0
TWI_MAX = 20.0

WBT_TRIES = 100
WBT_COOL = 0.2

KEEP_TMP = False


# ============================================================
# 2. 相对路径
# ============================================================

THIS_FILE = Path(__file__).resolve()
PROJECT_DIR = THIS_FILE.parents[1]
try:
    from app_runtime.paths import (
        BASE_DIR as APP_BASE_DIR,
        LOCAL_DATASET_DIR as APP_LOCAL_DATASET_DIR,
    )

    PROJECT_DIR = APP_BASE_DIR
    LOCAL_DATASET_DIR = APP_LOCAL_DATASET_DIR
except Exception:
    LOCAL_DATASET_DIR = PROJECT_DIR / "local_dataset"

DEM_ALL_DIR = LOCAL_DATASET_DIR / "dem_all"
REMOTE_SENSING_DIR = LOCAL_DATASET_DIR / "remote_sensing"

OUTPUT_DIR = PROJECT_DIR / "data" / "examples" / "湖南石门"
OUT_STATIC_NPY = OUTPUT_DIR / "static_data.npy"
OUT_GRID_META_JSON = OUTPUT_DIR / "grid_meta.json"


# ============================================================
# 3. 基础工具
# ============================================================

def log(msg: str):
    print(f"[gen_data] {msg}", flush=True)


def clean_array(arr, dtype=np.float32):
    arr = np.asarray(arr, dtype=dtype)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(dtype, copy=False)


def find_remote_sensing_file(keyword: str) -> Path:
    candidates = []
    for p in REMOTE_SENSING_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in [".tif", ".tiff", ".img"]:
            if keyword.lower() in p.stem.lower():
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(f"在 {REMOTE_SENSING_DIR} 中找不到包含关键词 {keyword} 的栅格文件")

    candidates = sorted(candidates, key=lambda x: len(str(x)))
    return candidates[0]


def build_target_profile_from_lonlat(lon, lat):
    transformer = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    center_x, center_y = transformer.transform(lon, lat)

    width_m = COL_WINDOW * PIXEL_SIZE
    height_m = ROW_WINDOW * PIXEL_SIZE

    west = center_x - width_m / 2.0
    north = center_y + height_m / 2.0

    transform = from_origin(west, north, PIXEL_SIZE, PIXEL_SIZE)

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "width": COL_WINDOW,
        "height": ROW_WINDOW,
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": np.nan,
    }

    profile["_center_lon"] = float(lon)
    profile["_center_lat"] = float(lat)
    profile["_center_x"] = float(center_x)
    profile["_center_y"] = float(center_y)
    profile["_west"] = float(west)
    profile["_east"] = float(west + width_m)
    profile["_north"] = float(north)
    profile["_south"] = float(north - height_m)

    return profile


def tif2np(tif_path: str):
    with rasterio.open(tif_path) as src:
        data = src.read(1)
        profile = src.profile.copy()
    return data, profile


def write_tif(array: np.ndarray, profile: dict, out_tif: str, nodata=-9999.0):
    arr = np.asarray(array, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=nodata, posinf=nodata, neginf=nodata)

    prof = profile.copy()
    prof.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        width=arr.shape[1],
        height=arr.shape[0],
        nodata=nodata,
        BIGTIFF="IF_SAFER",
    )

    with rasterio.open(out_tif, "w", **prof) as dst:
        dst.write(arr.astype(np.float32), 1)


def build_grid_meta_from_profile(profile: dict) -> dict:
    transform = profile["transform"]
    a, b, c, d, e, f = (
        float(transform.a),
        float(transform.b),
        float(transform.c),
        float(transform.d),
        float(transform.e),
        float(transform.f),
    )
    width = int(profile["width"])
    height = int(profile["height"])
    west = c
    north = f
    east = c + a * width + b * height
    south = f + d * width + e * height
    return {
        "schema": "flash_flood_grid_meta_v1",
        "source": "services/static_generation.py",
        "projected_crs": str(profile["crs"]),
        "geographic_crs": "EPSG:4326",
        "central_meridian": 111.0,
        "linear_unit": "m",
        "width": width,
        "height": height,
        "pixel_size_x": abs(a),
        "pixel_size_y": abs(e),
        "transform": [a, b, c, d, e, f],
        "transform_convention": "x = a*(col+0.5) + b*(row+0.5) + c; y = d*(col+0.5) + e*(row+0.5) + f",
        "bounds_projected": {
            "west": float(min(west, east)),
            "south": float(min(south, north)),
            "east": float(max(west, east)),
            "north": float(max(south, north)),
        },
        "center": {
            "lon": float(profile["_center_lon"]),
            "lat": float(profile["_center_lat"]),
            "x": float(profile["_center_x"]),
            "y": float(profile["_center_y"]),
        },
    }


# ============================================================
# 4. DEM 读取：HGT 瓦片方式
# ============================================================

def _format_tile_name(lat_deg: int, lon_deg: int) -> str:
    ns = "N" if lat_deg >= 0 else "S"
    ew = "E" if lon_deg >= 0 else "W"
    return f"{ns}{abs(lat_deg):02d}{ew}{abs(lon_deg):03d}"


def _parse_hgt_name(hgt_path: str):
    name = os.path.splitext(os.path.basename(hgt_path))[0]
    m = re.match(r"^([NS])(\d{1,2})([EW])(\d{1,3})$", name, re.IGNORECASE)
    if not m:
        raise ValueError(f"非法 HGT 文件名: {hgt_path}")

    ns, lat, ew, lon = m.groups()
    lat = int(lat) * (1 if ns.upper() == "N" else -1)
    lon = int(lon) * (1 if ew.upper() == "E" else -1)
    return lat, lon


def _open_hgt_as_dataset(hgt_path: str):
    file_size = os.path.getsize(hgt_path)
    n = int(round(math.sqrt(file_size / 2)))
    data = np.fromfile(hgt_path, dtype=">i2").reshape((n, n))

    res = 1.0 / (n - 1)
    lat0, lon0 = _parse_hgt_name(hgt_path)

    west = lon0
    north = lat0 + 1.0
    transform = from_origin(west, north, res, res)

    mem = MemoryFile()
    ds = mem.open(
        driver="GTiff",
        dtype="int16",
        count=1,
        width=n,
        height=n,
        crs="EPSG:4326",
        transform=transform,
        nodata=-32768,
    )
    ds.write(data, 1)
    return ds


def _build_hgt_index(root_dir: Path):
    idx = {}
    for dirpath, _, files in os.walk(root_dir):
        for fn in files:
            if fn.lower().endswith(".hgt"):
                key = os.path.splitext(fn)[0].lower()
                idx[key] = os.path.join(dirpath, fn)
    return idx


def _find_needed_hgt_tiles(minx, miny, maxx, maxy):
    lat_start = math.floor(miny)
    lat_end = math.ceil(maxy) - 1
    lon_start = math.floor(minx)
    lon_end = math.ceil(maxx) - 1

    tiles = []
    for lat in range(lat_start, lat_end + 1):
        for lon in range(lon_start, lon_end + 1):
            tiles.append(_format_tile_name(lat, lon))

    return sorted(set(tiles))


def read_dem_from_hgt_tiles(target_profile: dict) -> np.ndarray:
    west = target_profile["_west"]
    east = target_profile["_east"]
    south = target_profile["_south"]
    north = target_profile["_north"]

    minx_wgs84, miny_wgs84, maxx_wgs84, maxy_wgs84 = transform_bounds(
        TARGET_CRS,
        "EPSG:4326",
        west,
        south,
        east,
        north,
        densify_pts=21,
    )

    hgt_index = _build_hgt_index(DEM_ALL_DIR)
    tiles = _find_needed_hgt_tiles(minx_wgs84, miny_wgs84, maxx_wgs84, maxy_wgs84)

    found = [hgt_index[t.lower()] for t in tiles if t.lower() in hgt_index]
    missing = [t for t in tiles if t.lower() not in hgt_index]

    if missing:
        raise RuntimeError(f"输出范围内缺少 HGT 瓦片: {missing}")
    if not found:
        raise RuntimeError("没有找到任何可用 HGT 瓦片")

    log(f"DEM HGT 瓦片数: {len(found)}")

    datasets = [_open_hgt_as_dataset(p) for p in found]
    mosaic, mosaic_transform = rio_merge(datasets, nodata=-32768)

    for ds in datasets:
        ds.close()

    dem = np.full((ROW_WINDOW, COL_WINDOW), np.nan, dtype=np.float32)

    reproject(
        source=mosaic[0].astype(np.float32),
        destination=dem,
        src_transform=mosaic_transform,
        src_crs="EPSG:4326",
        src_nodata=-32768,
        dst_transform=target_profile["transform"],
        dst_crs=TARGET_CRS,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
        num_threads=2,
    )

    return dem.astype(np.float32)


# ============================================================
# 5. 遥感数据读取
# ============================================================

def read_mosaic_to_target(mosaic_tif: Path, target_profile: dict) -> np.ndarray:
    if not mosaic_tif.exists():
        raise FileNotFoundError(f"找不到遥感栅格: {mosaic_tif}")

    with rasterio.open(mosaic_tif) as src:
        src_nodata = src.nodata if src.nodata is not None else SRC_FALLBACK_NODATA

        with WarpedVRT(
            src,
            crs=target_profile["crs"],
            transform=target_profile["transform"],
            width=target_profile["width"],
            height=target_profile["height"],
            resampling=OUTPUT_RESAMPLING,
            src_nodata=src_nodata,
            nodata=np.nan,
            dtype=OUTPUT_DTYPE,
        ) as vrt:
            arr = vrt.read(1, out_dtype="float32", masked=False)
            mask = vrt.read_masks(1)
            arr = np.where(mask == 0, np.nan, arr)

    return arr.astype(np.float32)


# ============================================================
# 6. WhiteboxTools
# ============================================================

def _exists_valid_raster(path: str) -> bool:
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        return False
    try:
        with rasterio.open(path) as ds:
            _ = ds.read(1, window=((0, min(1, ds.height)), (0, min(1, ds.width))))
        return True
    except Exception:
        return False


def _run_wbt_step(fn, out_path: str, what: str, *args, tries=WBT_TRIES, cool=WBT_COOL, **kwargs):
    for attempt in range(1, tries + 1):
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:
            pass

        try:
            with open(os.devnull, "w") as devnull, \
                    contextlib.redirect_stdout(devnull), \
                    contextlib.redirect_stderr(devnull):
                fn(*args, **kwargs)
        except Exception as e:
            log(f"[WARN] {what} 执行异常: {type(e).__name__}: {e}")
            time.sleep(cool)
            continue

        for _ in range(5):
            if _exists_valid_raster(out_path):
                return
            time.sleep(cool)

        if attempt < tries:
            log(f"[重试] {what} 第 {attempt} 次失败，准备重试")
            time.sleep(cool * 2)

    raise FileNotFoundError(f"{what} 未生成或无效: {out_path}")


def _patch_whitebox_no_console(wbt_module) -> None:
    if os.name != "nt" or getattr(wbt_module, "_FLASHFLOOD_NO_CONSOLE_PATCHED", False):
        return

    original_popen = wbt_module.Popen
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    startupinfo_cls = getattr(subprocess, "STARTUPINFO", None)
    startf_use_showwindow = getattr(subprocess, "STARTF_USESHOWWINDOW", 1)

    def hidden_popen(*args, **kwargs):
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | create_no_window
        if startupinfo_cls is not None:
            startupinfo = kwargs.get("startupinfo") or startupinfo_cls()
            startupinfo.dwFlags |= startf_use_showwindow
            startupinfo.wShowWindow = 0
            kwargs["startupinfo"] = startupinfo
        return original_popen(*args, **kwargs)

    wbt_module.Popen = hidden_popen
    wbt_module._FLASHFLOOD_NO_CONSOLE_PATCHED = True


def _local_whitebox_binary_dir(wbt_module) -> Path:
    """Resolve a bundled WhiteboxTools executable without network fallback."""

    module_dir = Path(wbt_module.__file__).resolve().parent
    executable_name = "whitebox_tools.exe" if os.name == "nt" else "whitebox_tools"
    for candidate in (module_dir, module_dir / "WBT"):
        if (candidate / executable_name).is_file():
            return candidate
    raise FileNotFoundError(
        f"本地 WhiteboxTools 可执行文件缺失：{module_dir}。请重新安装或重新打包软件。"
    )


def build_wbt(work_dir: str):
    import whitebox.whitebox_tools as wbt_module

    _patch_whitebox_no_console(wbt_module)
    binary_dir = _local_whitebox_binary_dir(wbt_module)
    previous_wbt_path = os.environ.get("WBT_PATH")
    os.environ["WBT_PATH"] = str(binary_dir)
    try:
        wbt = wbt_module.WhiteboxTools()
    finally:
        if previous_wbt_path is None:
            os.environ.pop("WBT_PATH", None)
        else:
            os.environ["WBT_PATH"] = previous_wbt_path
    wbt.set_whitebox_dir(str(binary_dir))
    wbt.verbose = False
    wbt.start_minimized = True
    wbt.set_working_dir(work_dir)

    try:
        wbt.set_max_procs(1)
    except Exception:
        pass

    return wbt


# ============================================================
# 7. 正邻填洼：保留自实现 myfill
# ============================================================

def myfill(input_tif, filled_dem, flat_increment=1e-3):
    with rasterio.open(input_tif) as src:
        prof = src.profile
        nodata = src.nodata
        dem = src.read(1).astype(np.float64)

    H, W = dem.shape

    if nodata is None:
        valid = np.isfinite(dem)
    else:
        valid = (dem != nodata) & np.isfinite(dem)

    filled = dem.copy()
    visited = np.zeros_like(valid, dtype=bool)
    pq = []

    for c in range(W):
        if valid[0, c] and not visited[0, c]:
            visited[0, c] = True
            heapq.heappush(pq, (filled[0, c], 0, c))
        if valid[H - 1, c] and not visited[H - 1, c]:
            visited[H - 1, c] = True
            heapq.heappush(pq, (filled[H - 1, c], H - 1, c))

    for r in range(H):
        if valid[r, 0] and not visited[r, 0]:
            visited[r, 0] = True
            heapq.heappush(pq, (filled[r, 0], r, 0))
        if valid[r, W - 1] and not visited[r, W - 1]:
            visited[r, W - 1] = True
            heapq.heappush(pq, (filled[r, W - 1], r, W - 1))

    nbrs4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while pq:
        h, r, c = heapq.heappop(pq)
        for dr, dc in nbrs4:
            rn, cn = r + dr, c + dc
            if 0 <= rn < H and 0 <= cn < W and valid[rn, cn] and not visited[rn, cn]:
                if filled[rn, cn] < h:
                    filled[rn, cn] = h
                visited[rn, cn] = True
                heapq.heappush(pq, (filled[rn, cn], rn, cn))

    flat_candidate = np.zeros_like(valid, dtype=bool)

    for r in range(H):
        for c in range(W):
            if not valid[r, c]:
                continue
            h0 = filled[r, c]
            same = False
            for dr, dc in nbrs4:
                rn, cn = r + dr, c + dc
                if 0 <= rn < H and 0 <= cn < W and valid[rn, cn]:
                    if filled[rn, cn] == h0:
                        same = True
            if same:
                flat_candidate[r, c] = True

    seeds = deque()
    dist = np.full_like(filled, fill_value=-1, dtype=np.int32)

    for r in range(H):
        for c in range(W):
            if not valid[r, c]:
                continue
            h0 = filled[r, c]
            for dr, dc in nbrs4:
                rn, cn = r + dr, c + dc
                if 0 <= rn < H and 0 <= cn < W and valid[rn, cn]:
                    if filled[rn, cn] < h0:
                        if dist[rn, cn] == -1:
                            dist[rn, cn] = 0
                            seeds.append((rn, cn))

    while seeds:
        r, c = seeds.popleft()
        for dr, dc in nbrs4:
            rn, cn = r + dr, c + dc
            if 0 <= rn < H and 0 <= cn < W and valid[rn, cn]:
                if flat_candidate[rn, cn] and dist[rn, cn] == -1:
                    dist[rn, cn] = dist[r, c] + 1
                    seeds.append((rn, cn))

    inc_mask = dist > 0
    if np.any(inc_mask):
        filled[inc_mask] = filled[inc_mask] + flat_increment * dist[inc_mask].astype(np.float64)

    out = filled.astype(np.float32)

    prof = prof.copy()
    prof.update(dtype="float32")

    with rasterio.open(filled_dem, "w", **prof) as dst:
        dst.write(out, 1)


# ============================================================
# 8. 地形变量计算与归一化
# ============================================================

def _nan_to_num(a, fill=0.0):
    return np.nan_to_num(a, nan=fill, posinf=fill, neginf=fill)


def _clip01(a):
    return np.clip(a, 0.0, 1.0)


def _safe_log1p(a):
    a = np.asarray(a, dtype=np.float32)
    a = np.clip(a, 0.0, None)
    return np.log1p(a).astype(np.float32)


def _compute_slope_aspect_numpy(dem_filled: np.ndarray, pixel_size: float):
    dzdy, dzdx = np.gradient(dem_filled.astype(np.float32), pixel_size, pixel_size)

    slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2)).astype(np.float32)

    aspect_rad = np.arctan2(dzdy, -dzdx).astype(np.float32)
    aspect_rad = np.where(aspect_rad < 0, aspect_rad + 2 * np.pi, aspect_rad).astype(np.float32)

    sin_aspect = np.sin(aspect_rad).astype(np.float32)
    cos_aspect = np.cos(aspect_rad).astype(np.float32)

    return slope_rad, sin_aspect, cos_aspect


def normalize_slope_rad(slope_rad: np.ndarray):
    return _clip01(np.asarray(slope_rad, dtype=np.float32) / np.float32(SLOPE_RAD_MAX)).astype(np.float32)


def normalize_flow_acc_log(flow_acc_cells: np.ndarray):
    return _clip01(_safe_log1p(flow_acc_cells) / np.float32(FLOW_ACC_LOG_MAX)).astype(np.float32)


def normalize_sin_cos(v: np.ndarray):
    return _clip01((np.asarray(v, dtype=np.float32) + 1.0) / 2.0).astype(np.float32)


def normalize_hand(hand_m: np.ndarray):
    return _clip01(_safe_log1p(hand_m) / np.float32(np.log1p(HAND_MAX_M))).astype(np.float32)


def normalize_dist(dist_m: np.ndarray):
    return _clip01(_safe_log1p(dist_m) / np.float32(np.log1p(DIST_MAX_M))).astype(np.float32)


def normalize_twi(twi: np.ndarray):
    x = np.asarray(twi, dtype=np.float32)
    x = np.clip(x, 0.0, TWI_MAX) / np.float32(TWI_MAX)
    return _clip01(x).astype(np.float32)


def normalize_static_data(static_data: np.ndarray) -> np.ndarray:
    """
    对最终 static_data 做保存前归一化：
    0 dem  / 8500
    1 lai  / 20
    2 sand / 100
    3 clay / 100
    4 som  / 100

    其余通道已经是 0~1 范围或 0/1 mask。
    """
    x = clean_array(static_data, dtype=np.float32)

    x[0] = x[0] / 8500.0
    x[1] = x[1] / 20.0
    x[2] = x[2] / 100.0
    x[3] = x[3] / 100.0
    x[4] = x[4] / 100.0

    x = clean_array(x, dtype=np.float32)
    # Training uses elevation / 8500, including terrain below sea level.
    x[1:] = np.clip(x[1:], 0.0, 1.0)

    return x


def _prepare_hydrology_dem(
    input_tif: str,
    custom_filled_tif: str,
    whitebox_filled_tif: str,
    wbt,
    *,
    use_custom_fill: bool = True,
    use_whitebox_fill: bool = True,
) -> tuple[str, list[str]]:
    """Apply the selected depression-filling steps in their canonical order."""
    current_tif = input_tif
    applied_steps: list[str] = []
    if use_custom_fill:
        log("开始自实现四邻域填洼 myfill")
        myfill(current_tif, custom_filled_tif)
        current_tif = custom_filled_tif
        applied_steps.append("custom_4_neighbor_priority_queue_fill")
    else:
        log("跳过自实现四邻域填洼 myfill")

    if use_whitebox_fill:
        log("Whitebox: fill_depressions")
        _run_wbt_step(
            wbt.fill_depressions,
            whitebox_filled_tif,
            "填洼DEM",
            current_tif,
            whitebox_filled_tif,
        )
        current_tif = whitebox_filled_tif
        applied_steps.append("whitebox_fill_depressions")
    else:
        log("跳过 Whitebox fill_depressions")
    return current_tif, applied_steps


def compute_terrain_features(
    dem: np.ndarray,
    target_profile: dict,
    *,
    use_custom_fill: bool = True,
    use_whitebox_fill: bool = True,
    on_fraction=lambda f: None,
) -> dict:
    if not (use_custom_fill and use_whitebox_fill):
        raise ValueError("PINE requires both depression-filling steps.")
    tmp_dir = tempfile.mkdtemp(prefix="gen_data_wbt_", dir=str(PROJECT_DIR))
    log(f"临时目录: {tmp_dir}")

    try:
        input_tif = os.path.join(tmp_dir, "dem.tif")
        filled0_tif = os.path.join(tmp_dir, "filled0.tif")
        filled_tif = os.path.join(tmp_dir, "filled.tif")

        flow_acc_tif = os.path.join(tmp_dir, "acc_cells.tif")
        streams_tif = os.path.join(tmp_dir, "streams.tif")
        hand_tif = os.path.join(tmp_dir, "hand_classic.tif")
        dist_to_stream_tif = os.path.join(tmp_dir, "dist_to_stream_downslope.tif")

        slope_tif = os.path.join(tmp_dir, "slope_rad.tif")
        sca_tif = os.path.join(tmp_dir, "sca.tif")
        twi_tif = os.path.join(tmp_dir, "twi.tif")

        write_tif(dem, target_profile, input_tif, nodata=-9999.0)

        wbt = build_wbt(tmp_dir)

        H, W = dem.shape
        total_cells = H * W
        flow_threshold = int(np.round(river_dens_alpha * total_cells))

        hydrology_dem_tif, filling_steps = _prepare_hydrology_dem(
            input_tif,
            filled0_tif,
            filled_tif,
            wbt,
            use_custom_fill=bool(use_custom_fill),
            use_whitebox_fill=bool(use_whitebox_fill),
        )

        on_fraction(0.25)
        log("Whitebox: d8_flow_accumulation")
        _run_wbt_step(
            wbt.d8_flow_accumulation,
            flow_acc_tif,
            "汇流格数",
            hydrology_dem_tif,
            flow_acc_tif,
            "cells",
        )

        log("Whitebox: extract_streams")
        _run_wbt_step(
            wbt.extract_streams,
            streams_tif,
            "河网",
            flow_acc_tif,
            streams_tif,
            float(flow_threshold),
        )

        on_fraction(0.48)
        log("Whitebox: elevation_above_stream")
        _run_wbt_step(
            wbt.elevation_above_stream,
            hand_tif,
            "HAND",
            hydrology_dem_tif,
            streams_tif,
            hand_tif,
        )

        log("Whitebox: downslope_distance_to_stream")
        _run_wbt_step(
            wbt.downslope_distance_to_stream,
            dist_to_stream_tif,
            "沿流路到河道距离",
            hydrology_dem_tif,
            streams_tif,
            dist_to_stream_tif,
        )

        on_fraction(0.71)
        log("Whitebox: slope radians")
        _run_wbt_step(
            wbt.slope,
            slope_tif,
            "坡度",
            hydrology_dem_tif,
            slope_tif,
            1.0,
            "radians",
        )

        log("Whitebox: d_inf_flow_accumulation")
        _run_wbt_step(
            wbt.d_inf_flow_accumulation,
            sca_tif,
            "D∞比贡献面积",
            hydrology_dem_tif,
            sca_tif,
            "Specific Contributing Area",
        )

        on_fraction(0.89)
        log("Whitebox: wetness_index")
        _run_wbt_step(
            wbt.wetness_index,
            twi_tif,
            "地形湿度指数",
            sca_tif,
            slope_tif,
            twi_tif,
        )

        with rasterio.open(hydrology_dem_tif) as src:
            ground = src.read(1, masked=True)
            if np.ma.is_masked(ground) or not np.isfinite(ground.data).all():
                raise ValueError("Double-filled model DEM contains missing elevations.")
            dem_filled = np.asarray(ground.data, dtype=np.float32)
        flow_acc_cells, _ = tif2np(flow_acc_tif)
        streams_raw, _ = tif2np(streams_tif)
        hand_raw, _ = tif2np(hand_tif)
        dist_to_stream_raw, _ = tif2np(dist_to_stream_tif)
        twi_raw, _ = tif2np(twi_tif)

        flow_acc_cells = _nan_to_num(flow_acc_cells, fill=0.0).astype(np.float32)
        streams_mask = (streams_raw > 0).astype(np.float32)
        hand_m = _nan_to_num(hand_raw, fill=0.0).astype(np.float32)
        dist_to_stream_m = _nan_to_num(dist_to_stream_raw, fill=0.0).astype(np.float32)
        twi = _nan_to_num(twi_raw, fill=0.0).astype(np.float32)

        slope_rad, sin_aspect, cos_aspect = _compute_slope_aspect_numpy(
            dem_filled,
            pixel_size=PIXEL_SIZE,
        )

        slope_rad_norm = normalize_slope_rad(slope_rad)
        flow_acc_log_norm = normalize_flow_acc_log(flow_acc_cells)
        sin_aspect_norm = normalize_sin_cos(sin_aspect)
        cos_aspect_norm = normalize_sin_cos(cos_aspect)
        hand_norm = normalize_hand(hand_m)
        dist_to_stream_norm = normalize_dist(dist_to_stream_m)
        twi_norm = normalize_twi(twi)

        return {
            "model_dem_m": dem_filled,
            "slope_rad_norm": clean_array(slope_rad_norm),
            "flow_acc_log_norm": clean_array(flow_acc_log_norm),
            "sin_aspect_norm": clean_array(sin_aspect_norm),
            "cos_aspect_norm": clean_array(cos_aspect_norm),
            "streams_mask": clean_array(streams_mask),
            "hand_norm": clean_array(hand_norm),
            "dist_to_stream_norm": clean_array(dist_to_stream_norm),
            "twi_norm": clean_array(twi_norm),
            "flow_threshold_cells": flow_threshold,
            "depression_filling": {
                "custom_4_neighbor": bool(use_custom_fill),
                "whitebox_fill_depressions": bool(use_whitebox_fill),
                "applied_steps": filling_steps,
            },
        }

    finally:
        if KEEP_TMP:
            log(f"保留临时目录: {tmp_dir}")
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
# 9. 主构建函数
# ============================================================

def check_array(name: str, arr: np.ndarray):
    arr = np.asarray(arr)
    finite = np.isfinite(arr)

    print("=" * 80)
    print(name)
    print(f"shape    : {arr.shape}")
    print(f"dtype    : {arr.dtype}")
    print(f"finite   : {float(finite.mean()):.4f}")
    print(f"min      : {np.min(arr)}")
    print(f"max      : {np.max(arr)}")
    print(f"mean     : {np.mean(arr)}")


def build_static_data():
    log(f"PROJECT_DIR = {PROJECT_DIR}")
    log(f"DEM_ALL_DIR = {DEM_ALL_DIR}")
    log(f"REMOTE_SENSING_DIR = {REMOTE_SENSING_DIR}")
    log(f"OUT_STATIC_NPY = {OUT_STATIC_NPY}")

    target_profile = build_target_profile_from_lonlat(CENTER_LON, CENTER_LAT)

    log(f"中心经纬度: lon={CENTER_LON}, lat={CENTER_LAT}")
    log(f"中心投影坐标: x={target_profile['_center_x']:.3f}, y={target_profile['_center_y']:.3f}")

    log("读取 DEM")
    dem = clean_array(read_dem_from_hgt_tiles(target_profile))

    lai_tif = find_remote_sensing_file("lai")
    sand_tif = find_remote_sensing_file("sand")
    clay_tif = find_remote_sensing_file("clay")
    som_tif = find_remote_sensing_file("som")

    log(f"LAI  = {lai_tif}")
    log(f"sand = {sand_tif}")
    log(f"clay = {clay_tif}")
    log(f"som  = {som_tif}")

    log("读取 LAI")
    lai = clean_array(read_mosaic_to_target(lai_tif, target_profile))

    log("读取 sand")
    sand = clean_array(read_mosaic_to_target(sand_tif, target_profile))

    log("读取 clay")
    clay = clean_array(read_mosaic_to_target(clay_tif, target_profile))

    log("读取 som")
    som = clean_array(read_mosaic_to_target(som_tif, target_profile))

    log("计算地形静态特征")
    terrain = compute_terrain_features(dem, target_profile)

    static_channel_names = [
        "dem_norm",
        "lai_norm",
        "sand_norm",
        "clay_norm",
        "som_norm",
        "slope_rad_norm",
        "flow_acc_log_norm",
        "sin_aspect_norm",
        "cos_aspect_norm",
        "streams_mask",
        "hand_norm",
        "dist_to_stream_norm",
        "twi_norm",
    ]

    arrays = [
        terrain["model_dem_m"],
        lai,
        sand,
        clay,
        som,
        terrain["slope_rad_norm"],
        terrain["flow_acc_log_norm"],
        terrain["sin_aspect_norm"],
        terrain["cos_aspect_norm"],
        terrain["streams_mask"],
        terrain["hand_norm"],
        terrain["dist_to_stream_norm"],
        terrain["twi_norm"],
    ]

    static_data_raw = np.stack(arrays, axis=0).astype(np.float32)
    static_data_raw = clean_array(static_data_raw)

    static_data = normalize_static_data(static_data_raw)

    data_dict = {
        "static_data": static_data,
        "static_channel_names": static_channel_names,
        "profile": target_profile,
        "meta": {
            "center_lon": CENTER_LON,
            "center_lat": CENTER_LAT,
            "target_crs": TARGET_CRS,
            "height": ROW_WINDOW,
            "width": COL_WINDOW,
            "pixel_size": PIXEL_SIZE,
            "static_data_shape": list(static_data.shape),
            "static_channel_names": static_channel_names,
            "nan_inf_fill_value": 0.0,
            "flow_threshold_cells": int(terrain["flow_threshold_cells"]),
            "normalization": {
                "dem": "dem / 8500",
                "lai": "lai / 20",
                "sand": "sand / 100",
                "clay": "clay / 100",
                "som": "som / 100",
                "others": "already normalized, then all channels clipped to [0, 1]",
            },
            "terrain_preprocess": [
                *terrain["depression_filling"]["applied_steps"],
                "whitebox_d8_flow_accumulation",
                "whitebox_extract_streams",
                "whitebox_elevation_above_stream",
                "whitebox_downslope_distance_to_stream",
                "whitebox_slope",
                "whitebox_d_inf_flow_accumulation",
                "whitebox_wetness_index",
            ],
        },
    }

    return data_dict


def save_static_data(data_dict: dict):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    static_data = data_dict["static_data"]
    np.save(OUT_STATIC_NPY, static_data)
    grid_meta = build_grid_meta_from_profile(data_dict["profile"])
    from core.dem_contract import dem_metadata
    grid_meta["model_dem"] = dem_metadata(static_data)
    OUT_GRID_META_JSON.write_text(json.dumps(grid_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    log(f"已保存 static_data.npy: {OUT_STATIC_NPY}")
    log(f"grid_meta.json: {OUT_GRID_META_JSON}")
    log(f"shape = {static_data.shape}")
    log(f"dtype = {static_data.dtype}")


# ============================================================
# 10. 测试入口
# ============================================================

if __name__ == "__main__":
    data_dict = build_static_data()

    static_data = data_dict["static_data"]
    names = data_dict["static_channel_names"]

    for i, name in enumerate(names):
        check_array(f"{i}: {name}", static_data[i])

    print("=" * 80)
    print("static_data")
    print(f"shape: {static_data.shape}")
    print(f"dtype: {static_data.dtype}")
    print(f"finite: {float(np.isfinite(static_data).mean()):.4f}")

    save_static_data(data_dict)
