"""NOAA Stage IV one-hour precipitation, from the Iowa Environmental Mesonet archive."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from time import sleep

import numpy as np
from rasterio.io import MemoryFile
from rasterio.warp import Resampling
import requests

from services.pine_online import get, warp
from services.pine_weather import HOUR, UTC, _utc_hour


def interval(start, end):
    start, end = _utc_hour(start), _utc_hour(end)
    n = (end - start) // HOUR
    if not 1 <= n <= 500 or end > datetime.now(UTC):
        raise ValueError("NOAA Stage IV: select 1 to 500 completed historical hours (UTC).")
    return [start + HOUR * (i + 1) for i in range(n)]


def download(end):
    url = f"https://mesonet.agron.iastate.edu/archive/data/{end:%Y/%m/%d}/stage4/ST4.{end:%Y%m%d%H}.01h.grib"
    for retry in range(3):
        try:
            with get(url, stream=True) as response:
                if response.status_code == 404:
                    raise ValueError(f"NOAA Stage IV: missing hour ending {end.isoformat()} ({url}).")
                body = bytearray()
                for part in response.iter_content(256 * 1024):
                    body.extend(part)
                    if len(body) > 16 * 1024**2:
                        raise ValueError(f"Oversize Stage IV response: {url}")
                if body[:4] != b"GRIB" or body[-4:] != b"7777":
                    raise ValueError(f"Incomplete Stage IV GRIB: {url}")
                return bytes(body), url
        except requests.RequestException:
            if retry == 2:
                raise
            sleep(1 + retry)


def frames(hours_ending, profile, received=None):
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(hours_ending), 4):
            batch = hours_ending[i:i+4]
            jobs = {pool.submit(download, end): end for end in batch}
            files = {}
            for count, job in enumerate(as_completed(jobs), 1):
                files[jobs[job]] = job.result()
                if received:
                    received(i+count)
            for end in batch:
                body, url = files.pop(end)
                with MemoryFile(body) as mem, mem.open() as ds:
                    tags = ds.tags(1)
                    if (tags.get("GRIB_ELEMENT") != "APCP01"
                            or tags.get("GRIB_UNIT") != "[kg/(m^2)]"
                            or int(tags["GRIB_VALID_TIME"].split()[0]) != int(end.timestamp())):
                        raise ValueError(f"Unexpected precipitation units, accumulation or timestamp: {url}")
                    src = ds.read(1, masked=True).astype("float32").filled(np.nan)
                    arr = warp(src, ds.transform, ds.crs, profile, Resampling.nearest)
                if not np.isfinite(arr).all() or arr.min() < 0:
                    raise ValueError(f"NOAA Stage IV: no complete US coverage for this window/hour: {url}")
                yield end, arr, url
