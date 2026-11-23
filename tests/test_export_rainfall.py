import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.image_export.api import build_plot_options, render_prepared_comparison_frame
from core.image_export.preparation import prepare_comparison_plot_data
from settings import RAINFALL_LOG1P_MAX_MM


class ComparisonRainfallTest(unittest.TestCase):
    def test_cumulative_panel_sums_hourly_mm_per_cell(self):
        mm = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        dataset = {
            "grid_meta": {"transform": [30, 0, 0, 0, -30, 90], "width": 3,
                          "height": 3, "projected_crs": "EPSG:32618"},
            "forecast": np.ones((2, 3, 3, 3), dtype=np.float32),
            "static": np.ones((13, 3, 3), dtype=np.float32),
            "rainfall": np.log1p(mm) / np.log1p(RAINFALL_LOG1P_MAX_MM),
        }
        with tempfile.TemporaryDirectory() as tmp:
            section = Path(tmp) / "section.json"
            section.write_text('{"start":[0,0],"end":[1,1]}', encoding="utf8")
            data = prepare_comparison_plot_data("a", "b", section, result_loader=lambda _: dataset)
            np.testing.assert_allclose(data["cumulative_rain"], mm.cumsum(axis=0), rtol=1e-6)
            options = build_plot_options("a", "b", section, language="en_US")
            with render_prepared_comparison_frame(data, options, 1, dpi=50) as frame:
                self.assertGreater(np.ptp(np.asarray(frame.convert("L"))), 0)
