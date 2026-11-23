"""Resolve an explicit UTC interval to traceable hourly precipitation amounts."""
from datetime import datetime, timedelta, timezone
import math

from services.pine_online import get

UTC = timezone.utc
HOUR = timedelta(hours=1)
FIRST_HOUR = datetime(1940, 1, 1, tzinfo=UTC)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
RECENT = "https://api.open-meteo.com/v1/forecast"
FORECAST = "https://api.met.no/weatherapi/locationforecast/2.0/compact"


def _utc_hour(t):
    if not isinstance(t, datetime) or t.utcoffset() is None:
        raise ValueError("请填写带时区的起止整点。")
    t = t.astimezone(UTC)
    if t.minute or t.second or t.microsecond:
        raise ValueError("请选择整点。")
    return t


def _open_meteo(lon, lat, start, end, archive):
    url = ARCHIVE if archive else RECENT
    model = "era5" if archive else "best_match"
    # Open-Meteo dates label the END of the accumulation. Include midnight
    # on the next calendar day when that is the final required end stamp.
    params = dict(latitude=lat, longitude=lon, hourly="precipitation", models=model,
                  start_date=(start+HOUR).date().isoformat(), end_date=end.date().isoformat(),
                  timezone="GMT", timeformat="unixtime", precipitation_unit="mm", cell_selection="nearest")
    with get(url, params=params) as resp:
        resp.raise_for_status()
        payload = resp.json()
    stamps, amounts = payload["hourly"]["time"], payload["hourly"]["precipitation"]
    if (payload["hourly_units"]["precipitation"] != "mm" or payload["utc_offset_seconds"] != 0
            or len(stamps) != len(amounts) or len(set(stamps)) != len(stamps)):
        raise ValueError("Invalid Open-Meteo hourly response")
    hours = {EPOCH + timedelta(seconds=t) - HOUR: v for t,v in zip(stamps, amounts)}
    return hours, {"source": "ERA5 / ECMWF, Copernicus via Open-Meteo" if archive else "Open-Meteo recent model forecast",
                   "kind": "reanalysis" if archive else "recent_model_not_observations", "url": url,
                   "query": params, "grid_lon_lat": [payload["longitude"],payload["latitude"]]}


def _met_norway(lon, lat):
    params = {"lat": f"{lat:.4f}", "lon": f"{lon:.4f}"}
    with get(FORECAST, params=params) as resp:
        resp.raise_for_status()
        forecast = resp.json()["properties"]
    if forecast["meta"]["units"]["precipitation_amount"] != "mm":
        raise ValueError("Unexpected precipitation units")
    hours = {}
    for row in forecast["timeseries"]:
        details = row["data"].get("next_1_hours", {}).get("details", {})
        if "precipitation_amount" in details:
            hours[datetime.fromisoformat(row["time"].replace("Z", "+00:00"))] = details["precipitation_amount"]
    return hours, {"source":"MET Norway Locationforecast (CC BY 4.0)", "kind":"forecast",
                   "url":FORECAST, "query":params, "forecast_updated":forecast["meta"]["updated_at"]}


def hourly(lon, lat, start, end, received=None):
    start, end = _utc_hour(start), _utc_hour(end)
    if not FIRST_HOUR <= start < end or end-start > 500*HOUR:
        raise ValueError("请选择自 1940 年起、长度为 1 至 500 小时的时段。")
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    cutoff = now.replace(hour=0) - timedelta(days=5)
    segments, times, values = [], [], []
    for kind, left, right in (("archive", start, min(end,cutoff)),
                              ("recent", max(start,cutoff), min(end,now)),
                              ("forecast", max(start,now), end)):
        if left >= right:
            continue
        if kind == "forecast":
            hours, meta = _met_norway(lon,lat)
        else:
            hours, meta = _open_meteo(lon,lat,left,right,kind=="archive")
        meta.update(start_utc=left.isoformat(), end_exclusive_utc=right.isoformat())
        segments.append(meta)
        t = left
        while t < right:
            v = hours.get(t)
            if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{meta['source']}: 缺少逐小时降雨：{t:%Y-%m-%d %H:%M} UTC")
            values.append(float(v))
            times.append(t.isoformat())
            t += HOUR
        if received:
            received(len(values))
    return values, {"source": " + ".join(s["source"] for s in segments), "segments": segments,
                    "position":[lon,lat], "hour_start_utc":times, "rainfall_values_mm":values,
                    "start_utc":start.isoformat(), "end_exclusive_utc":end.isoformat(),
                    "spatial_fill":"uniform point series", "variable":"total precipitation (mm water equivalent)"}
