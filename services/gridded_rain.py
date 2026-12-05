"""Map distributed hourly precipitation samples onto PINE's saved basin grid."""
from datetime import datetime, timedelta
import math

import numpy as np
from pyproj import Transformer

from services.pine_online import get
from services import pine_weather as weather


def _geographic(profile, rows, cols):
    affine = profile["transform"]
    x = affine.c + affine.a * cols + affine.b * rows
    y = affine.f + affine.d * cols + affine.e * rows
    to_lon_lat = Transformer.from_crs(profile["crs"], "EPSG:4326", always_xy=True)
    lon, lat = to_lon_lat.transform(x, y, errcheck=True)
    if not np.isfinite(lon).all() or not np.isfinite(lat).all():
        raise ValueError("流域网格无法转换为经纬度。")
    return np.asarray(lon), np.asarray(lat)


def _era5_cells(profile):
    """Round each pixel centre to the nearest ERA5 0.25 degree grid centre."""
    height, width = profile["height"], profile["width"]
    rows = np.arange(height, dtype=np.float64)[:, None] + 0.5
    cols = np.arange(width, dtype=np.float64)[None, :] + 0.5
    lon, lat = _geographic(profile, rows, cols)
    lon_id = np.floor((lon + 180.0) * 4 + 0.5).astype(np.int32) % 1440
    lat_id = np.floor((lat + 90.0) * 4 + 0.5).astype(np.int32)
    ids, lookup = np.unique(lat_id * 1440 + lon_id, return_inverse=True)
    points = [(int(i % 1440) / 4 - 180, int(i // 1440) / 4 - 90) for i in ids]
    return points, lookup.reshape(height, width).astype(np.int32)


def _sample_blocks(profile):
    """Point forecast APIs do not expose a common native grid for all models."""
    height, width = profile["height"], profile["width"]
    nr, nc = min(5, height), min(5, width)
    row_edges = np.linspace(0, height, nr + 1, dtype=int)
    col_edges = np.linspace(0, width, nc + 1, dtype=int)
    rows = (row_edges[1:] + row_edges[:-1]) / 2
    cols = (col_edges[1:] + col_edges[:-1]) / 2
    xs, ys = np.meshgrid(cols, rows)
    lons, lats = _geographic(profile, ys, xs)
    points = list(zip(lons.ravel().tolist(), lats.ravel().tolist()))
    row_ids = np.repeat(np.arange(nr), np.diff(row_edges))
    col_ids = np.repeat(np.arange(nc), np.diff(col_edges))
    lookup = row_ids[:, None] * nc + col_ids[None, :]
    return points, lookup.astype(np.int32)


def _values(available, wanted, point):
    values = []
    for hour in wanted:
        rain = available.get(hour)
        if (not isinstance(rain, (float, int)) or isinstance(rain, bool)
                or not math.isfinite(rain) or rain < 0):
            raise ValueError(f"缺少逐小时降雨或雨量无效：{hour:%Y-%m-%d %H:%M} UTC，格点 {point}")
        values.append(rain)
    return values


def _open_meteo_cells(points, wanted, archive):
    station_values, provenance = [], []
    url = weather.ARCHIVE if archive else weather.RECENT
    model = "era5" if archive else "best_match"
    common = dict(hourly="precipitation", models=model, timezone="GMT", timeformat="unixtime",
                  precipitation_unit="mm", cell_selection="nearest",
                  start_date=(wanted[0] + weather.HOUR).date().isoformat(),
                  end_date=(wanted[-1] + weather.HOUR).date().isoformat())
    # Response timestamps mark the end of each hourly accumulation.
    stamps = [int((hour + weather.HOUR - weather.EPOCH).total_seconds()) for hour in wanted]
    for offset in range(0, len(points), 32):
        batch = points[offset:offset + 32]
        params = dict(common, longitude=",".join(f"{x:.6f}" for x, _ in batch),
                      latitude=",".join(f"{y:.6f}" for _, y in batch),
                      elevation=",".join("nan" for _ in batch))
        with get(url, params=params) as response:
            response.raise_for_status()
            payload = response.json()
        locations = [payload] if isinstance(payload, dict) else payload
        if not isinstance(locations, list) or len(locations) != len(batch):
            raise ValueError("Open-Meteo 返回的降雨格点数量不完整。")
        for index, (point, location) in enumerate(zip(batch, locations)):
            times = location["hourly"]["time"]
            rain = location["hourly"]["precipitation"]
            if (location.get("location_id", index) != index
                    or location["hourly_units"]["precipitation"] != "mm"
                    or location["utc_offset_seconds"] != 0
                    or len(times) != len(rain) or len(set(times)) != len(times)):
                raise ValueError("Open-Meteo 降雨格点顺序、单位或时间轴无效。")
            actual = [float(location["longitude"]), float(location["latitude"])]
            if not all(map(math.isfinite, actual)):
                raise ValueError("Open-Meteo 返回了无效格点坐标。")
            if archive and (abs((actual[0] - point[0] + 180) % 360 - 180) > 1e-3
                            or abs(actual[1] - point[1]) > 1e-3):
                raise ValueError(f"ERA5 返回了错误格点：请求 {point}，返回 {actual}")
            timed = dict(zip(times, rain))
            available = {hour: timed.get(stamp) for hour, stamp in zip(wanted, stamps)}
            station_values.append(_values(available, wanted, point))
            provenance.append(dict(requested_lon_lat=list(point), grid_lon_lat=actual))
    segment = dict(source="ERA5 / ECMWF, Copernicus via Open-Meteo" if archive else "Open-Meteo recent model forecast",
                   kind="reanalysis" if archive else "recent_model_not_observations", url=url,
                   query=common, source_points=provenance)
    return station_values, segment


def _met_cells(points, wanted):
    station_values, provenance = [], []
    for lon, lat in points:
        available, meta = weather._met_norway(lon, lat)
        station_values.append(_values(available, wanted, (lon, lat)))
        provenance.append(dict(requested_lon_lat=[float(meta["query"]["lon"]), float(meta["query"]["lat"])],
                               forecast_updated=meta["forecast_updated"]))
    return station_values, dict(source="MET Norway Locationforecast (CC BY 4.0)", kind="forecast",
                                url=weather.FORECAST, source_points=provenance)


def hourly_fields(profile, start, end, received=None):
    """Fetch all source series, then stream one float32 basin raster per requested hour."""
    start, end = weather._utc_hour(start), weather._utc_hour(end)
    if not weather.FIRST_HOUR <= start < end or end - start > 500 * weather.HOUR:
        raise ValueError("请选择自 1940 年起、长度为 1 至 500 小时的时段。")
    if profile["height"] < 1 or profile["width"] < 1:
        raise ValueError("流域网格大小无效。")
    now = datetime.now(weather.UTC).replace(minute=0, second=0, microsecond=0)
    cutoff = now.replace(hour=0) - timedelta(days=5)
    segments, series, times = [], [], []
    layouts = {}
    for kind, left, right in (("archive", start, min(end, cutoff)),
                              ("recent", max(start, cutoff), min(end, now)),
                              ("forecast", max(start, now), end)):
        if left >= right:
            continue
        archive = kind == "archive"
        if archive not in layouts:
            layouts[archive] = _era5_cells(profile) if archive else _sample_blocks(profile)
        points, lookup = layouts[archive]
        hours = [left + i * weather.HOUR for i in range((right - left) // weather.HOUR)]
        if kind == "forecast":
            values, segment = _met_cells(points, hours)
        else:
            values, segment = _open_meteo_cells(points, hours, archive)
        segment.update(start_utc=left.isoformat(), end_exclusive_utc=right.isoformat(),
                       sample_count=len(points),
                       sampling=("nearest ERA5 native 0.25-degree grid centre for each basin pixel" if archive
                                 else "point API at centre of each of up to 5 x 5 basin subwindows; constant within each subwindow"))
        segments.append(segment)
        series.append((np.asarray(values, dtype=np.float32).T, lookup))
        times.extend(hour.isoformat() for hour in hours)
        if received:
            received(len(times))
    report = dict(source=" + ".join(s["source"] for s in segments), segments=segments,
                  variable="total precipitation (mm water equivalent)",
                  start_utc=start.isoformat(), end_exclusive_utc=end.isoformat(),
                  hour_start_utc=times, spatial_fill="distributed hourly rainfall on saved basin grid")
    frames = (values[lookup] for rows, lookup in series for values in rows)
    return frames, report
