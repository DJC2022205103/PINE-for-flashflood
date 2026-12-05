"""Check the full online rain path against known hourly grid-cell values."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
from pyproj import Transformer

from core.rainfall_prepare import normalize_rainfall, online_rainfall


class GriddedRainTest(TestCase):
    # These UTC hours span midnight, so the upstream response must use
    # hour-ending times on both calendar days.
    start = datetime(2023, 7, 9, 22, tzinfo=timezone.utc)
    hour = timedelta(hours=1)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.basin = self.root / "basin"
        self.basin.mkdir()
        to_projected = Transformer.from_crs(4326, 32649, always_xy=True)
        x, y = to_projected.transform(112, 34)
        # A small, asymmetric projected raster spanning multiple ERA5 cells.
        self.width, self.height = 11, 7
        self.west, self.north = x - 22940, y + 16750
        self.step = 4700
        grid = dict(projected_crs="EPSG:32649", width=self.width, height=self.height,
                    input_lon=112, input_lat=34,
                    transform=[self.step, 0, self.west, 0, -self.step, self.north])
        (self.basin / "grid_meta.json").write_text(json.dumps(grid), encoding="utf8")

    def fetch(self, value_for):
        """Return a wire-format Open-Meteo response for every requested cell."""
        def download(url, params):
            self.assertEqual(params["models"], "era5")
            self.assertEqual(params["timezone"], "GMT")
            self.assertEqual(params["end_date"], "2023-07-10")
            lons = [float(v) for v in str(params["longitude"]).split(",")]
            lats = [float(v) for v in str(params["latitude"]).split(",")]
            self.assertEqual(len(lats), len(lons))
            rows = []
            for i, (lon, lat) in enumerate(zip(lons, lats)):
                amounts = [value_for(lon, lat, k) for k in range(3)]
                stamps = [int((self.start + self.hour * k).timestamp()) for k in range(3)]
                rows.append(dict(location_id=i, longitude=lon, latitude=lat, utc_offset_seconds=0,
                                 hourly_units={"precipitation": "mm"},
                                 hourly={"time": stamps, "precipitation": amounts}))
            response = MagicMock()
            response.__enter__.return_value.json.return_value = rows if len(rows) > 1 else rows[0]
            return response
        return patch("services.gridded_rain.get", side_effect=download)

    def generate(self):
        return online_rainfall("basin", 112, 34, self.start, self.start + 2*self.hour,
                               "fp16", self.root)

    def test_native_era5_cells_are_mapped_to_the_saved_projected_pixels(self):
        def value(lon, lat, k):
            return 20 + 12*(lon - 112) + 4*(lat - 34) + 5*k
        with self.fetch(value):
            output = self.generate()
        mm = np.load(output["rainfall_mm_path"])
        norm = np.load(output["rainfall_path"])
        self.assertEqual(mm.shape, (2, self.height, self.width))
        self.assertEqual(norm.dtype, np.float16)
        to_wgs84 = Transformer.from_crs(32649, 4326, always_xy=True)
        for row in range(self.height):
            for column in range(self.width):
                lon, lat = to_wgs84.transform(self.west + (column+.5)*self.step,
                                              self.north - (row+.5)*self.step)
                cell_lon, cell_lat = round(lon*4)/4, round(lat*4)/4
                for t in range(2):
                    self.assertAlmostEqual(mm[t, row, column], value(cell_lon, cell_lat, t+1))
        self.assertGreater(np.ptp(mm[0]), 0)
        np.testing.assert_array_equal(norm, normalize_rainfall(mm).astype(np.float16))
        report = json.loads(Path(output["report_path"]).read_text(encoding="utf8"))
        self.assertEqual(report["hour_start_utc"], [self.start.isoformat(),
                                                    (self.start + self.hour).isoformat()])

    def test_equal_source_cells_produce_equal_pixel_values(self):
        with self.fetch(lambda lon, lat, k: float(k - 1) if k else 0.):
            output = self.generate()
        mm = np.load(output["rainfall_mm_path"])
        np.testing.assert_array_equal(mm[0], np.zeros((self.height, self.width)))
        np.testing.assert_array_equal(mm[1], np.ones((self.height, self.width)))

    def test_bad_source_cell_preserves_all_previous_outputs(self):
        names = ("rainfall_mm.npy", "rainfall.npy", "rainfall_online_report.json")
        for name in names:
            (self.basin / name).write_bytes(b"old " + name.encode())
        before = {p.name for p in self.basin.iterdir()}
        with self.fetch(lambda lon, lat, k: None if lon > 112 and k == 2 else 1.):
            with self.assertRaises(ValueError):
                self.generate()
        for name in names:
            self.assertEqual((self.basin / name).read_bytes(), b"old " + name.encode())
        self.assertEqual({p.name for p in self.basin.iterdir()}, before)

    def test_recent_and_forecast_keep_distributed_points_across_midnight(self):
        now = datetime(2023, 7, 10, tzinfo=timezone.utc)
        class FixedClock(datetime):
            @classmethod
            def now(cls, tz):
                return now.astimezone(tz)

        def amount(lon, lat):
            return round(5 + 2*(lon - 112) + (lat - 34), 1)

        def recent_request(url, params):
            self.assertEqual(params["models"], "best_match")
            coordinates = zip(map(float, params["longitude"].split(",")),
                              map(float, params["latitude"].split(",")))
            payload = [dict(latitude=lat, longitude=lon, utc_offset_seconds=0,
                            hourly_units={"precipitation": "mm"},
                            hourly={"time": [int(now.timestamp())],
                                    "precipitation": [amount(lon, lat)]})
                       for lon, lat in coordinates]
            response = MagicMock()
            response.__enter__.return_value.json.return_value = payload
            return response

        def met_request(url, params):
            value = 10 + amount(float(params["lon"]), float(params["lat"]))
            response = MagicMock()
            response.__enter__.return_value.json.return_value = {"properties": {
                "meta": {"units": {"precipitation_amount": "mm"}, "updated_at": now.isoformat()},
                "timeseries": [{"time": now.isoformat(), "data": {
                    "next_1_hours": {"details": {"precipitation_amount": value}}}}]}}
            return response

        with patch("services.gridded_rain.datetime", FixedClock), \
                patch("services.gridded_rain.get", side_effect=recent_request), \
                patch("services.pine_weather.get", side_effect=met_request):
            result = online_rainfall("basin", 112, 34, now-self.hour, now+self.hour,
                                     "fp16", self.root)
        frames = np.load(result["rainfall_mm_path"])
        for frame in frames:
            self.assertGreater(np.ptp(frame), 0)
            self.assertGreater(frame[0,-1], frame[-1,0])
        np.testing.assert_allclose(frames[1] - frames[0], 10, atol=.001)
        report = json.loads(Path(result["report_path"]).read_text(encoding="utf8"))
        self.assertEqual(report["hour_start_utc"], [(now-self.hour).isoformat(), now.isoformat()])
        self.assertEqual([s["kind"] for s in report["segments"]],
                         ["recent_model_not_observations", "forecast"])
