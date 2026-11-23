import unittest
from unittest.mock import patch

import numpy as np

from services import pine_online


class StaticLayersTest(unittest.TestCase):
    def run_layers(self, field, class_mask):
        profile = {}
        def vegetation(target):
            target["_soil_class_mask"] = class_mask
            return np.ones_like(field)
        def soil(*args, **kwargs):
            return field.copy()
        progress = []
        with patch.object(pine_online, "lai", vegetation), patch("services.pine_soil.read_soil", soil):
            layers = pine_online.land_layers(profile, progress.append)
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 1)
        return profile, layers

    def test_only_classified_gap_can_use_extended_policy(self):
        field = np.full((100,100), 27, dtype="float32")
        field[:,48:54] = np.nan
        mask = ~np.isfinite(field)
        profile, layers = self.run_layers(field, mask)
        self.assertTrue(np.allclose(layers[1:], 27))
        self.assertEqual(profile["_soil_policy"]["layers"]["sand"]["land_class_interpolated"], 600)
        with self.assertRaisesRegex(ValueError, "coverage insufficient"):
            self.run_layers(field, np.zeros_like(mask))

    def test_large_missing_area_still_fails_even_if_classified(self):
        field = np.ones((100,100), dtype="float32")
        field[:15] = np.nan
        with self.assertRaisesRegex(ValueError, "coverage insufficient"):
            self.run_layers(field, ~np.isfinite(field))

    def test_layer_failure_is_named(self):
        with patch.object(pine_online, "lai", side_effect=OSError("offline")), patch("services.pine_soil.read_soil"):
            with self.assertRaisesRegex(RuntimeError, "MODIS LAI: offline"):
                pine_online.land_layers({})


if __name__ == "__main__":
    unittest.main()
