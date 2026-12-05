from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from affine import Affine
from pyproj import Transformer
from rasterio.io import MemoryFile

from services.stage4 import frames


class Stage4MappingTest(TestCase):
    hour_end = datetime(2023, 7, 10, 0, tzinfo=timezone.utc)

    def setUp(self):
        # Use an equal-area source and a UTM destination to exercise the actual warp.
        lon, lat = -74.1, 41.37
        sx, sy = Transformer.from_crs(4326, 5070, always_xy=True).transform(lon, lat)
        tx, ty = Transformer.from_crs(4326, 32618, always_xy=True).transform(lon, lat)
        self.src_transform = Affine(4000, 0, sx-8000, 0, -4000, sy+8000)
        self.profile = dict(crs="EPSG:32618", width=64, height=48,
                            transform=Affine(100, 0, tx-3200, 0, -100, ty+2400))
        self.native = np.arange(16, dtype=np.float32).reshape(4, 4)
        self.native[1, 1] = 0  # Dry is valid and distinct from missing.

    def payload(self, cells, stamp=None):
        with MemoryFile() as mem:
            with mem.open(driver="GTiff", width=4, height=4, count=1, dtype="float32",
                          transform=self.src_transform, crs="EPSG:5070", nodata=-9999) as ds:
                ds.write(cells, 1)
                end = stamp or self.hour_end
                ds.update_tags(1, GRIB_ELEMENT="APCP01", GRIB_UNIT="[kg/(m^2)]",
                               GRIB_VALID_TIME=f"{int(end.timestamp())} sec UTC")
            return mem.read()

    def load(self, cells, profile=None, stamp=None):
        body = self.payload(cells, stamp)
        with patch("services.stage4.download", return_value=(body, "test-stage4")):
            return list(frames([self.hour_end], profile or self.profile))

    def test_reprojects_distinct_source_cells_onto_projected_pixels(self):
        (end, frame, url), = self.load(self.native)
        self.assertEqual((end, url), (self.hour_end, "test-stage4"))
        rows, cols = np.indices((self.profile["height"], self.profile["width"]))
        x, y = self.profile["transform"] * (cols + .5, rows + .5)
        sx, sy = Transformer.from_crs(32618, 5070, always_xy=True).transform(x, y)
        source_col, source_row = (~self.src_transform) * (sx, sy)
        expected = self.native[np.floor(source_row).astype(int), np.floor(source_col).astype(int)]
        self.assertIn(0, np.unique(expected))
        self.assertGreater(len(np.unique(expected)), 1)
        np.testing.assert_array_equal(frame, expected)

    def test_partial_gap_and_outside_domain_are_rejected(self):
        missing = self.native.copy()
        missing[1, 1] = -9999
        with self.assertRaisesRegex(ValueError, "no complete US coverage"):
            self.load(missing)
        henan = dict(self.profile, crs="EPSG:32649", transform=Affine(100, 0, 592000, 0, -100, 3764000))
        with self.assertRaisesRegex(ValueError, "no complete US coverage"):
            self.load(self.native, henan)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            self.load(self.native, stamp=self.hour_end - timedelta(hours=1))
