import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from core.rainfall_prepare import stage4_rainfall
from services.stage4 import interval


class Stage4Test(TestCase):
    start = datetime(2023,7,9,23,tzinfo=timezone.utc)

    def test_midnight_and_bad_intervals(self):
        end = self.start+timedelta(hours=2)
        self.assertEqual([t.hour for t in interval(self.start,end)], [0,1])
        for bad in (self.start, self.start+timedelta(minutes=15), self.start+timedelta(hours=501)):
            with self.assertRaises(ValueError):
                interval(self.start,bad)

    def test_missing_hour_preserves_all_previous_outputs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"basin"
            path.mkdir()
            grid = dict(input_lon=1,input_lat=2,width=3,height=2,projected_crs="EPSG:32618",
                        transform=[30,0,500000,0,-30,4600000])
            (path/"grid_meta.json").write_text(json.dumps(grid))
            outputs = ["rainfall.npy","rainfall_mm.npy","rainfall_online_report.json"]
            for name in outputs:
                (path/name).write_bytes(b"previous")
            def incomplete(hours, profile, received):
                received(1)
                yield hours[0],np.ones((2,3),np.float32),"hour1"
                raise ValueError("missing hour")
            events = []
            with patch("services.stage4.frames",incomplete), self.assertRaisesRegex(ValueError,"missing hour"):
                stage4_rainfall("basin",1,2,self.start,self.start+timedelta(hours=2),"fp16",Path(tmp),
                               progress=lambda p,s:events.append((p,s)))
            self.assertEqual(events,[(0,"已获取小时 0/2"),(20,"已获取小时 1/2"),(40,"已写入小时 1/2")])
            self.assertFalse(list(path.glob(".stage4-*")))
            self.assertEqual([(path/name).read_bytes() for name in outputs],[b"previous"]*3)
            with self.assertRaisesRegex(ValueError,"coordinates differ"):
                stage4_rainfall("basin",0,0,self.start,self.start+timedelta(hours=2),"fp16",Path(tmp))
