import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core.dem_contract import dem_metadata
from core.exporter import export_forecast_geotiffs
from core.forecast_queries import ForecastQueryMixin
from core.forecast_session import ForecastSession
from core.geospatial import NO_GRID, forecast_metadata_path
from core.image_export.preparation import prepare_comparison_plot_data
from core.result_repository import ForecastResultRepository, NO_RAIN, save_run


class ResultIntegrityTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.basin = self.root / "basin"
        self.basin.mkdir()
        self.path = self.root / "run.npy"
        self.rain_path = self.root / "run_rainfall.npy"
        self.sidecar = forecast_metadata_path(self.path)
        self.repo = ForecastResultRepository(self.root)
        self.fc = np.zeros((2, 3, 4, 5), dtype=np.float32)
        self.rain = np.full((1, 4, 5), 0.25, dtype=np.float32)
        static = np.ones((13, 4, 5), dtype=np.float32)
        np.save(self.basin / "static_data.npy", static)
        self.grid = dict(width=5, height=4, projected_crs="EPSG:32649", transform=[30,0,0,0,-30,120],
                         model_dem=dem_metadata(static), input_path=str(self.basin))
        save_run(self.path, self.fc, self.rain, self.grid)

    def test_moved_run_does_not_read_new_basin_rain(self):
        np.save(self.basin / "rainfall.npy", np.ones_like(self.rain))
        moved = self.root / "moved"
        moved.mkdir()
        for f in (self.path, self.rain_path, self.sidecar):
            f.rename(moved / f.name)
        loaded = self.repo.load(moved / self.path.name)
        np.testing.assert_array_equal(loaded.rainfall[:1], self.rain)
        self.assertFalse(loaded.rainfall[1].any())
        self.assertTrue(loaded.summary["has_spatial_grid"])

    def test_damaged_or_missing_snapshot_never_falls_back(self):
        for data in (b"bad", None):
            if data:
                self.rain_path.write_bytes(data)
            else:
                self.rain_path.unlink()
            np.save(self.basin / "rainfall.npy", self.rain)
            loaded = self.repo.load(self.path)
            self.assertIsNone(loaded.rainfall)
            self.assertIsNotNone(loaded.grid_meta)
        np.save(self.rain_path, np.ones((2,4,5), np.float32))
        self.assertIsNone(self.repo.load(self.path).rainfall)

    def test_invalid_grid_is_pixel_only(self):
        for sidecar in (None, "bad json", "[]", json.dumps(dict(self.grid, width=77)),
                        json.dumps(dict(self.grid, source="default_from_app_config")),
                        json.dumps(dict(self.grid, projected_crs="invalid")),
                        json.dumps(dict(self.grid, transform=[0.0]*6))):
            if sidecar is None:
                self.sidecar.unlink()
            else:
                self.sidecar.write_text(sidecar, encoding="utf8")
            loaded = self.repo.load(self.path)
            self.assertIsNone(loaded.grid_meta)
            query = ForecastQueryMixin()
            query.session = ForecastSession(forecast=loaded.forecast, grid_meta=loaded.grid_meta)
            self.assertNotIn("lon", query.get_point_values(1, 1, 1))
            with self.assertRaises(RuntimeError):
                query.get_point_values_by_lonlat(1,111,35)
            with self.assertRaisesRegex(ValueError, NO_GRID):
                export_forecast_geotiffs(self.fc, loaded.grid_meta, self.root / "tif")
            self.assertFalse((self.root / "tif").exists())

    def test_legacy_valid_grid_does_not_imply_known_rain(self):
        self.sidecar.write_text(json.dumps(self.grid), encoding="utf8")
        legacy = self.repo.load(self.path)
        self.assertIsNotNone(legacy.grid_meta)
        self.assertIsNone(legacy.rainfall)
        query = ForecastQueryMixin()
        query.session = ForecastSession(forecast=self.fc, static=legacy.static, grid_meta=legacy.grid_meta)
        with self.assertRaisesRegex(ValueError, NO_RAIN):
            query.get_point_hydrograph(1,1)

    def test_swapped_forecast_rejects_snapshot_and_grid(self):
        np.save(self.path, self.fc + 1)
        loaded = self.repo.load(self.path)
        self.assertIsNone(loaded.grid_meta)
        self.assertIsNone(loaded.rainfall)

    def test_shared_rain_panel_refuses_missing_or_different_inputs(self):
        dataset = self.repo.load(self.path).as_dict()
        for rain in (None, self.rain[:0], np.ones_like(dataset["rainfall"])):
            with self.assertRaises(ValueError):
                prepare_comparison_plot_data("a", "b", "unused",
                    result_loader=lambda p: dataset if p.name=="a" else dict(dataset, rainfall=rain))

    def test_failed_overwrite_restores_original_triplet(self):
        original_replace = Path.replace
        def fail_once(path, target):
            if target == self.path and path.name == self.path.name:
                raise OSError("locked")
            return original_replace(path, target)
        with patch.object(Path, "replace", fail_once), self.assertRaises(OSError):
            save_run(self.path, self.fc + 1, self.rain + 1, self.grid)
        loaded = self.repo.load(self.path)
        np.testing.assert_array_equal(loaded.forecast, self.fc)
        np.testing.assert_array_equal(loaded.rainfall[:1], self.rain)
