from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from core.rainfall_prepare import online_rainfall
from services import pine_weather as weather

H, UTC = timedelta(hours=1), timezone.utc


def response(blob):
    r = MagicMock()
    r.__enter__.return_value.json.return_value = blob
    return r


def archive_blob(first, amounts):
    return {"longitude":-74,"latitude":41.25,"utc_offset_seconds":0,"hourly_units":{"precipitation":"mm"},
            "hourly":{"time":[int((first+i*H-weather.EPOCH).total_seconds()) for i in range(len(amounts))],
                      "precipitation":amounts}}


class RainWindowTest(TestCase):
    def test_hour_ending_and_midnight_in_1950(self):
        start = datetime(1950,7,9,22,tzinfo=UTC)
        with patch.object(weather,"get",return_value=response(archive_blob(start,[100,2,7,4]))) as get:
            vals, meta = weather.hourly(-74,41,start.astimezone(timezone(8*H)),start+3*H)
        self.assertEqual(vals,[2,7,4])
        self.assertEqual(meta["hour_start_utc"][0],start.isoformat())
        self.assertEqual(meta["segments"][0]["kind"],"reanalysis")
        self.assertEqual(get.call_args.kwargs["params"]["end_date"],"1950-07-10")

    def test_all_three_sources_cover_adjacent_nonoverlapping_hours(self):
        now = datetime(2025,10,20,12,tzinfo=UTC)
        cutoff = datetime(2025,10,15,tzinfo=UTC)
        def download(url, params):
            if url == weather.FORECAST:
                return response({"properties":{"meta":{"units":{"precipitation_amount":"mm"},"updated_at":now.isoformat()},
                    "timeseries":[{"time":now.isoformat(),"data":{"next_1_hours":{"details":{"precipitation_amount":3}}}}]}})
            first,n,v = (cutoff,1,1) if url==weather.ARCHIVE else (cutoff+H,int((now-cutoff)/H),2)
            return response(archive_blob(first,[v]*n))
        class Clock(datetime):
            @classmethod
            def now(cls,tz):
                return now
        with patch.object(weather,"datetime",Clock), patch.object(weather,"_utc_hour",side_effect=lambda t:t), \
                patch.object(weather,"get",side_effect=download):
            vals, meta = weather.hourly(-74,41,cutoff-H,now+H)
        self.assertEqual(vals,[1]+[2]*int((now-cutoff)/H)+[3])
        self.assertEqual([s["kind"] for s in meta["segments"]],["reanalysis","recent_model_not_observations","forecast"])

    def test_null_and_missing_hours_leave_existing_files_untouched(self):
        start = datetime(2023,7,9,12,tzinfo=UTC)
        with TemporaryDirectory() as tmp:
            case=Path(tmp)/"US"
            case.mkdir()
            path=case/"rainfall.npy"
            path.write_bytes(b"previous")
            for amounts in ([0,None],[1],[-1,0],[float("nan"),2]):
                with patch.object(weather,"get",return_value=response(archive_blob(start+H,amounts))):
                    with self.assertRaisesRegex(ValueError,"缺少逐小时"):
                        online_rainfall("US",-74,41,start,start+2*H,"fp16",Path(tmp))
                self.assertEqual(path.read_bytes(),b"previous")
                self.assertEqual(list(case.iterdir()),[path])

    def test_both_endpoints_must_be_valid(self):
        start = datetime(2023,7,9,tzinfo=UTC)
        with patch.object(weather,"get") as get:
            for a,b in [(None,start),(start,None),(start,start),(start,start-H),
                        (start.replace(tzinfo=None),start+H),(start,start+501*H),
                        (start,start+timedelta(minutes=90)),(weather.FIRST_HOUR-H,weather.FIRST_HOUR)]:
                with self.assertRaises(ValueError):
                    weather.hourly(0,0,a,b)
            get.assert_not_called()
