"""Online raster acquisition on the existing PINE model grid."""
from __future__ import annotations

import math
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import rasterio
from rasterio.fill import fillnodata
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from app_runtime.paths import TEMP_DIR

CACHE = TEMP_DIR / "online-v1"
SINUS = "+proj=sinu +R=6371007.181 +units=m +no_defs"
SOILS = {
    "sand": ("2525662", "sand.wfraction_usda.3a1a1a", 1),
    "clay": ("2525663", "clay.wfraction_usda.3a1a1a", 1),
    "som": ("2525553", "organic.carbon_usda.6a1c", 5 * 1.724),
}


_connections = threading.local()


def get(url, **options):
    headers = {"User-Agent": "PINE-Flood/1.0 " + os.getenv("PINE_CONTACT", ""), **options.pop("headers", {})}
    if not hasattr(_connections, "session"):
        _connections.session = requests.Session()
    response = _connections.session.get(url, headers=headers, timeout=(12, 45), **options)
    if response.status_code != 404:
        try:
            response.raise_for_status()
        except Exception:
            response.close()
            raise
    return response


def bounds(profile, crs):
    box = array_bounds(profile["height"], profile["width"], profile["transform"])
    return transform_bounds(profile["crs"], crs, *box, densify_pts=31)


def warp(array, transform, crs, profile, resampling=Resampling.bilinear):
    result = np.full((profile["height"], profile["width"]), np.nan, np.float32)
    reproject(array.astype("float32"), result, src_transform=transform, src_crs=crs,
              src_nodata=np.nan, dst_transform=profile["transform"], dst_crs=profile["crs"],
              dst_nodata=np.nan, resampling=resampling)
    return result


def valid_grid(array, label, radius):
    valid = np.isfinite(array)
    if valid.all():
        return array
    if valid.mean() >= 0.95:
        array = fillnodata(array, mask=valid.astype("uint8"), max_search_distance=radius)
        if np.isfinite(array).all():
            return array
    raise ValueError(f"{label}: coverage insufficient ({valid.mean():.1%} valid); no synthetic zero fill.")


def local_crs(lon, lat):
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Invalid longitude or latitude")
    if lat >= 84 or lat < -80:
        return "EPSG:3413" if lat >= 84 else "EPSG:3031"
    zone = min(60, int((lon + 180) // 6) + 1)
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _split_progress(count, callback):
    fractions, lock = [0.] * count, threading.Lock()
    def update(idx, fraction):
        with lock:
            fractions[idx] = max(fractions[idx], fraction)
            callback(sum(fractions) / count)
    return [lambda f, idx=i: update(idx, f) for i in range(count)]


def read_dem(profile, source, progress=lambda f: None):
    from services.pine_dem import native_crop
    from services.dem_sources import SOURCES, alternate_tile
    bbox = bounds(profile, "EPSG:4326")
    west, south, east, north = bbox
    if east < west:
        east += 360
    keys = [(lat, (lon+180)%360-180) for lat in range(math.floor(south), math.ceil(north))
            for lon in range(math.floor(west), math.ceil(east))]
    out = np.full((profile["height"], profile["width"]), np.nan, np.float32)
    updates = _split_progress(len(keys), progress)
    def load(idx):
        path = (native_crop(*keys[idx], 30, bbox, updates[idx]) if source == "cop30"
                else alternate_tile(*keys[idx],source,updates[idx]))
        updates[idx](1)
        return path
    with ThreadPoolExecutor(4) as pool:
        for path in pool.map(load, range(len(keys))):
            if path:
                with rasterio.open(path) as ds:
                    values = warp(ds.read(1, masked=True).astype("float32").filled(np.nan), ds.transform, ds.crs, profile)
                np.copyto(out, values, where=np.isfinite(values))
    return valid_grid(out, SOURCES[source], 4)


def lai(profile):
    from pyproj import Transformer
    lon, lat = profile["_center_lon"], profile["_center_lat"]
    west, south, east, north = bounds(profile, SINUS)
    x, y = Transformer.from_crs(4326, SINUS, always_xy=True).transform(lon, lat)
    width = math.ceil(max(x-west, east-x)/1000)+2
    height = math.ceil(max(y-south, north-y)/1000)+2
    # Retrieve adjacent ORNL subsets separately where sinusoidal distortion widens the footprint.
    slices = []
    providers = set()
    water_count = urban_count = 0
    soil_class_mask = np.zeros((profile["height"], profile["width"]), dtype=bool)
    inv = Transformer.from_crs(SINUS, 4326, always_xy=True)
    for cx in np.linspace(west, east, max(1, math.ceil(width/45))+1)[:-1]:
        span = (east-west)/max(1, math.ceil(width/45))
        for cy in np.linspace(south, north, max(1, math.ceil(height/45))+1)[:-1]:
            tall = (north-south)/max(1, math.ceil(height/45))
            clon, clat = inv.transform(cx+span/2, cy+tall/2)
            day = "A2022185" if lat >= 0 else "A2022001"
            params = dict(latitude=round(clat,6), longitude=round(clon,6), band="Lai_500m", startDate=day,
                          endDate=day, kmAboveBelow=math.ceil(tall/2000)+2, kmLeftRight=math.ceil(span/2000)+2)
            try:
                with get("https://modis.ornl.gov/rst/api/v1/MOD15A2H/subset", params=params, headers={"Accept":"application/json"}) as resp:
                    resp.raise_for_status()
                    blob = resp.json()
                providers.add("NASA ORNL")
            except (requests.RequestException, ValueError):
                from services.modis_mirror import subset
                from app_runtime.logging import get_app_logger
                get_app_logger().warning("MODIS ORNL unavailable; retrieving the same Terra composite from Azure.")
                blob = subset(day,cx,cy,cx+span,cy+tall)
                providers.add("Planetary Computer / Azure")
            rows, cols = int(blob["nrows"]), int(blob["ncols"])
            arr = np.array(blob["subset"][0]["data"], np.float32).reshape(rows, cols)
            water, urban = arr == 254, arr == 250
            measured = (arr >= 0) & (arr <= 100)
            arr[~measured] = np.nan
            # MOD15 classes 254/250 denote open water/urban, not measured LAI.
            # Estimate urban only from nearby measured vegetation, never from a water zero.
            if urban.any() and measured.any():
                nearby = fillnodata(arr.copy(), mask=measured.astype("uint8"), max_search_distance=5)
                replace = urban & np.isfinite(nearby)
                arr[replace] = nearby[replace]
                urban_count += int(replace.sum())
            arr[water] = 0
            water_count += int(water.sum())
            size = float(blob["cellsize"])
            tr = from_origin(float(blob["xllcorner"]),float(blob["yllcorner"])+rows*size,size,size)
            # Allow one native MODIS pixel for shoreline and grid alignment uncertainty.
            padded = np.pad(water | urban, 1)
            classified = np.logical_or.reduce([padded[i:i+rows,j:j+cols] for i in range(3) for j in range(3)])
            soil_class_mask |= warp(classified, tr, SINUS, profile, Resampling.nearest) == 1
            slices.append(warp(arr*float(blob["scale"]),tr,SINUS,profile))
    out = slices[0]
    for tile in slices[1:]:
        np.copyto(out, tile, where=np.isfinite(tile))
    result = valid_grid(out, "MOD15A2H LAI", 40)
    profile["_soil_class_mask"] = soil_class_mask
    profile["_lai_policy"] = {
        "providers": sorted(providers),
        "water_code_254": "open water assigned terrestrial LAI=0",
        "urban_code_250": "interpolated only from measured LAI within five native pixels",
        "subset_native_water_pixels": water_count, "subset_native_urban_interpolated": urban_count,
        "residual_gap_policy": "at least 95% valid; bounded gap fill within 40 model pixels",
    }
    return result


def land_layers(profile, progress=lambda f: None):
    from services.pine_soil import read_soil
    from concurrent.futures import as_completed, CancelledError
    from app_runtime.logging import get_app_logger
    updates = _split_progress(4, progress)
    labels, values = ["MODIS LAI", *SOILS.keys()], [None]*4
    stop = threading.Event()
    def soil_progress(idx, fraction):
        if stop.is_set():
            raise CancelledError()
        updates[idx](fraction)
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(lai, profile)] + [pool.submit(read_soil, profile, *spec,
                   lambda f,idx=i+1: soil_progress(idx,f), validate=False) for i,spec in enumerate(SOILS.values())]
        for fut in as_completed(futures):
            i = futures.index(fut)
            try:
                values[i] = fut.result()
            except Exception as exc:
                stop.set()
                for other in futures:
                    other.cancel()
                get_app_logger().exception("Layer failed: %s", labels[i])
                raise RuntimeError(f"{labels[i]}: {exc}") from exc
            get_app_logger().info("Layer ready: %s", labels[i])
            updates[i](1.)
    class_mask = profile.pop("_soil_class_mask")
    details = {}
    for i, label in enumerate(labels[1:], start=1):
        arr = values[i]
        measured = np.isfinite(arr)
        eligible = ~measured & class_mask
        repaired = 0
        if measured.mean() >= 0.90 and eligible.any():
            nearby = fillnodata(arr.copy(), mask=measured.astype("uint8"), max_search_distance=50)
            replace = eligible & np.isfinite(nearby)
            arr[replace] = nearby[replace]
            repaired = int(replace.sum())
        values[i] = valid_grid(arr, label, 30)
        details[label] = {"initial_valid_fraction": float(measured.mean()),
                          "land_class_interpolated": repaired,
                          "residual_interpolated": int((~measured).sum())-repaired}
    profile["_soil_policy"] = {"class_rule": "MODIS urban/water plus one native pixel; requires >=90% original coverage; estimated from valid soil within 50 model pixels",
                               "residual_rule": ">=95% coverage and 30 model pixels maximum; no zero fill", "layers": details}
    return values
