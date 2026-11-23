import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from core import static_prepare
from core.dem_contract import matches_dem
from services import static_generation as gs


class FilledGroundTest(TestCase):
    def test_double_fill_changes_model_channel(self):
        from app_runtime import configure_geospatial_runtime_environment
        configure_geospatial_runtime_environment()
        n = 64
        dem = np.broadcast_to(np.linspace(-20, 80, n, dtype=np.float32), (n,n)).copy()
        dem[32,32] = -50
        with TemporaryDirectory() as tmp, patch.object(gs,"PROJECT_DIR",Path(tmp)), \
                patch.object(static_prepare,"DEFAULT_HEIGHT",n), patch.object(static_prepare,"DEFAULT_WIDTH",n), \
                patch("services.pine_online.read_dem",return_value=dem), \
                patch("services.pine_online.land_layers",return_value=[np.ones_like(dem)]*4):
            result = static_prepare.build_static_dataset_for_lonlat("pit",-87.8,36.08,output_root=Path(tmp))
            data = np.load(result["static_path"])
            meta = json.loads(Path(result["grid_meta_path"]).read_text(encoding="utf8"))
            self.assertEqual(meta["dem_depression_filling"]["applied_steps"],
                             ["custom_4_neighbor_priority_queue_fill","whitebox_fill_depressions"])
            self.assertGreater(data[0,32,32]*8500,25)
            self.assertAlmostEqual(float(data[0,0,0]*8500),-20,places=4)
            self.assertTrue(matches_dem(data,meta))
            self.assertFalse(matches_dem(data,{"dem_depression_filling":meta["dem_depression_filling"]}))
            data[0,32,32] = dem[32,32]/8500
            self.assertFalse(matches_dem(data,meta))

    def test_cannot_select_single_fill(self):
        for first,second in ((True,False),(False,True),(False,False)):
            with self.assertRaisesRegex(ValueError,"both"):
                static_prepare.build_static_dataset_for_lonlat("pit",0,0,use_custom_fill=first,use_whitebox_fill=second)
