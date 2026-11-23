from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from services import pine_dem


class DemCacheTest(unittest.TestCase):
    def test_superset_crop_matches_independent_native_window(self):
        rng = np.random.default_rng(812)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile = root / "source.tif"
            with rasterio.open(tile, "w", driver="GTiff", width=256, height=256, count=1,
                               dtype="float32", transform=from_origin(0,1,1/256,1/256), crs="EPSG:4326",
                               tiled=True, blockxsize=32, blockysize=32, compress="deflate") as out:
                out.write(rng.normal(size=(256,256)).astype("float32"), 1)
            payload = tile.read_bytes()
            requested = []
            def block(url, start, end, etag=None):
                requested.append((start,end))
                return payload[start:end+1], "fixture-version"
            small = (.26,.36,.43,.49)
            def crop(box):
                result = pine_dem.native_crop(0,0,30,box)
                with rasterio.open(result) as raster:
                    return raster.transform, raster.read(1)
            with patch.object(pine_dem,"block",block):
                with patch.object(pine_dem,"CACHE",root/"independent"):
                    expected_t, expected = crop(small)
                with patch.object(pine_dem,"CACHE",root/"reuse"):
                    crop((.1,.2,.8,.9))
                    requested.clear()
                    actual_t, actual = crop(small)
                    self.assertEqual(requested, [(0,32767)])
            self.assertEqual(expected_t,actual_t)
            np.testing.assert_array_equal(expected,actual)
