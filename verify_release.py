"""Run via PINE.exe --verify INPUT_FOLDER REPORT.json in a writable directory."""
from pathlib import Path
import json
import traceback
from time import perf_counter
from datetime import datetime, timedelta, timezone

def verify(input_folder, report):
    from app_runtime.paths import ensure_project_dirs
    from PyQt5.QtWidgets import QApplication
    import numpy as np
    data = {"ok": False, "timings_s": {}}
    try:
        ensure_project_dirs()
        app = QApplication.instance() or QApplication([])
        from ui.main_window import MainWindow
        from ui.i18n import LANG_EN, LANG_ZH, set_language, retranslate_widget_tree
        set_language(LANG_EN, persist=False)
        window = MainWindow()
        def capture_progress(hours):
            events = []
            def receive(pct, label):
                window._on_prepare_progress(pct, label)
                assert window.progress_bar.value() == pct
                events.append((pct,label))
            def check():
                values = [p for p,_ in events]
                assert values == sorted(values) and values[0] == 0 and values[-2] < 100 == values[-1]
                assert [s for _,s in events if s.startswith("已写入小时")] == [
                    f"已写入小时 {n}/{hours}" for n in range(1,hours+1)]
                assert f"已获取小时 {hours}/{hours}" in [s for _,s in events]
                data["progress_events"] = len(events)
            return receive,check
        for lang,title in [(LANG_EN,"PINE | Flash Flood Simulator"),(LANG_ZH,"PINE | 山洪模拟"),(LANG_EN,"PINE | Flash Flood Simulator")]:
            set_language(lang, persist=False)
            retranslate_widget_tree(window)
            assert window.windowTitle() == window.header_label.text() == title
        data["window_size"] = [window.width(),window.height()]
        assert window.model_combo.count() == 1 and window.model_combo.currentText() == "final.onnx"
        assert [window.prepare_rain_method_combo.itemData(i) for i in range(window.prepare_rain_method_combo.count())] == ["list", "online", "stage4"]
        assert [window.static_source.itemData(i) for i in range(window.static_source.count())] == ["cop30","cop30_azure","nasadem","3dep"]
        if input_folder == "rain-stage4":
            from tempfile import TemporaryDirectory
            from core.rainfall_prepare import stage4_rainfall, normalize_rainfall
            from PyQt5.QtCore import QDateTime, Qt, QPoint, QPointF
            from PyQt5.QtGui import QWheelEvent
            window.prepare_rain_method_combo.setCurrentIndex(2)
            window.resize(1500, 1170)
            window.show()
            app.processEvents()
            window.rain_start.setDateTime(QDateTime.fromString("2026-07-09T04:00:00Z", Qt.ISODate))
            for editor,index,steps,want in [(window.rain_start,2,-3,"2023-07-09 04"),(window.rain_start,6,1,"2023-08-09 04"),
                     (window.rain_start,6,-1,"2023-07-09 04"),(window.rain_start,9,1,"2023-07-10 04"),
                     (window.rain_start,9,-1,"2023-07-09 04"),(window.rain_end,12,1,"2023-07-10 05"),
                     (window.rain_end,12,-1,"2023-07-10 04")]:
                edit = editor.lineEdit()
                y = edit.height()//2
                x = next(x for x in range(edit.width()) if edit.cursorPositionAt(QPoint(x,y)) == index)
                p = QPoint(x,y)
                ev = QWheelEvent(QPointF(p), QPointF(edit.mapToGlobal(p)), QPoint(), QPoint(0,120*steps),
                                 Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
                app.sendEvent(edit,ev)
                actual = editor.dateTime().toString("yyyy-MM-dd HH")
                assert actual == want, (actual,want)
            assert window.forecast_steps_spin.value() == 24
            start = datetime(2023,7,9,4,tzinfo=timezone.utc)
            grid = dict(projected_crs="EPSG:32618",width=1000,height=1000,transform=[30,0,557837.5578356871,0,-30,4590015.2360192025])
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"NY-QA"
                path.mkdir()
                (path/"grid_meta.json").write_text(json.dumps(grid),encoding="utf8")
                t = perf_counter()
                receive,check = capture_progress(24)
                result = stage4_rainfall("NY-QA",-74.101011,41.374175,start,start+timedelta(hours=24),"fp16",Path(tmp),progress=receive)
                check()
                data["timings_s"]["stage4_24h"] = round(perf_counter()-t,2)
                rain = np.load(result["rainfall_mm_path"])
                norm = np.load(result["rainfall_path"])
                assert rain.shape == norm.shape == (24,1000,1000)
                for a,b in zip(rain,norm):
                    np.testing.assert_array_equal(normalize_rainfall(a).astype(np.float16),b)
                total = rain.sum(axis=0)
                assert np.isfinite(total).all() and np.ptp(total) > 0
                meta = json.loads(Path(result["report_path"]).read_text(encoding="utf8"))
                assert meta["hour_start_utc"] == [(start+timedelta(hours=i)).isoformat() for i in range(24)]
                data.update(ok=True,shape=list(rain.shape),peak_mm=float(rain.max()),total_range_mm=[float(total.min()),float(total.max())],
                            mean_total_mm=float(total.mean(dtype=np.float64)),wheel_checks=7)
            window.close()
            Path(report).write_text(json.dumps(data,indent=2),encoding="utf8")
            return 0
        if input_folder in ("rain-window","rain-history","rain-recent","rain-henan"):
            from PyQt5.QtCore import QDateTime, Qt
            from tempfile import TemporaryDirectory
            from core.rainfall_prepare import online_rainfall
            window.prepare_rain_method_combo.setCurrentIndex(1)
            now = datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
            start = {"rain-window": now+timedelta(hours=2),"rain-history": datetime(2023,7,9,12,tzinfo=timezone.utc),
                     "rain-recent": now-timedelta(hours=2), "rain-henan": datetime(2026,11,16,10,tzinfo=timezone.utc)}[input_folder]
            count = 24 if input_folder in ("rain-history", "rain-henan") else 3
            lon, lat = (112.0, 34.0) if input_folder == "rain-henan" else (-74.101011, 41.374175)
            window.rain_start.setDateTime(QDateTime.fromSecsSinceEpoch(int(start.timestamp()),Qt.UTC))
            window.rain_end.setDateTime(window.rain_start.dateTime().addSecs(count*3600))
            assert window.rain_start.isEnabled() and window.rain_end.isEnabled()
            assert window.rain_start.dateTime().toSecsSinceEpoch() == int(start.timestamp())
            end = datetime.fromtimestamp(window.rain_end.dateTime().toSecsSinceEpoch(),timezone.utc)
            steps = window.forecast_steps_spin.value()
            assert steps == count
            with TemporaryDirectory() as tmp:
                receive,check = capture_progress(count)
                online = online_rainfall("release-test", lon, lat, start, end, "fp16", Path(tmp), progress=receive)
                check()
                rain = np.load(online["rainfall_mm_path"])
                meta = json.loads(Path(online["report_path"]).read_text(encoding="utf8"))
                assert rain.shape == (count,1000,1000) and np.isfinite(rain).all() and rain.min() >= 0
                assert meta["hour_start_utc"] == [(start + timedelta(hours=i)).isoformat() for i in range(count)]
                assert meta["end_exclusive_utc"] == end.isoformat()
                hourly_means = rain.mean(axis=(1, 2), dtype=np.float64)
                np.testing.assert_allclose(hourly_means, meta["hourly_window_mean_mm"])
                total = rain.sum(axis=0, dtype=np.float64)
                if input_folder in ("rain-history", "rain-henan"):
                    assert np.ptp(total) > 0 and meta["segments"][0]["kind"] == "reanalysis"
                normalized = np.load(online["rainfall_path"], mmap_mode="r")
                from core.rainfall_prepare import normalize_rainfall
                for original, saved in zip(rain, normalized):
                    np.testing.assert_array_equal(normalize_rainfall(original).astype(np.float16), saved)
                del normalized, saved
                if input_folder == "rain-henan":
                    from ui.rainfall_preview import RainfallPreview
                    preview = RainfallPreview(Path(online["output_dir"]), window)
                    try:
                        preview.step.setValue(2)
                        np.testing.assert_array_equal(preview.map._last_array, rain[1])
                        preview.mode.setCurrentIndex(1)
                        np.testing.assert_allclose(preview.map._last_array, total, rtol=2e-6)
                        data["rainfall_preview_verified"] = True
                    finally:
                        preview.close()
                        del preview.rain
                        preview.deleteLater()
                data.update(ok=True, shape=list(rain.shape), source=meta["source"], hours=meta["hour_start_utc"],
                            total_mm=float(total.mean()), peak_mm=float(rain.max()),
                            total_range_mm=[float(total.min()), float(total.max())],
                            spatially_varying_hours=int(np.count_nonzero(rain.max(axis=(1,2)) > rain.min(axis=(1,2)))))
            Path(report).write_text(json.dumps(data,indent=2),encoding="utf8")
            return 0
        from services.static_generation import build_wbt
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            build_wbt(tmp)
        if input_folder.startswith("online:"):
            mode, lon, lat, resolution = input_folder.split(":")[1:]
            from core.static_prepare import build_static_dataset_for_lonlat
            from core.rainfall_prepare import online_rainfall, prepare_rainfall_from_list
            from uuid import uuid4
            basin = "pine_test_" + uuid4().hex[:10]
            start = perf_counter()
            now = datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
            start, events = perf_counter(), []
            def tick(pct, label):
                events.append(pct)
                window._on_prepare_progress(pct, label)
                assert window.progress_bar.value() == pct
            # Qt widgets must only be updated on the GUI thread.
            from ui.task_runner import DataPrepareWorker
            worker = DataPrepareWorker(lambda cb: window.controller.prepare_static_dataset(
                basin,float(lon),float(lat),"fp16",mode,dem_source="cop30" if resolution=="30" else resolution,progress=cb),True)
            results, errors = [], []
            from PyQt5.QtCore import QEventLoop, QThread
            loop, thread = QEventLoop(), QThread()
            worker.moveToThread(thread)
            worker.progress.connect(tick)
            worker.finished.connect(results.append)
            worker.failed.connect(errors.append)
            worker.finished.connect(thread.quit)
            worker.failed.connect(thread.quit)
            thread.finished.connect(loop.quit)
            thread.started.connect(worker.run)
            thread.start()
            loop.exec_()
            thread.wait()
            if errors:
                raise errors[0]
            loc = results[0]
            assert events == sorted(events) and events[0] == 0 and events[-1] == 100 and len(set(events)) > 10
            data["progress_updates"] = len(set(events))
            data["timings_s"]["static"] = round(perf_counter()-start,2)
            static = np.load(loc["static_path"], mmap_mode="r")
            assert static.shape[-2:] == (1000,1000) and np.isfinite(static).all()
            del static
            start = perf_counter()
            online = online_rainfall(basin,float(lon),float(lat),now,now+timedelta(hours=24),"fp16")
            data["timings_s"]["online_rain_24h"] = round(perf_counter()-start,2)
            rain = np.load(online["rainfall_mm_path"], mmap_mode="r")
            assert rain.shape == (24,1000,1000) and np.isfinite(rain).all() and rain.min() >= 0
            del rain
            prepare_rainfall_from_list(basin,"10","fp16")
            input_folder = loc["output_dir"]
        result = window.controller.run_forecast(Path(input_folder),forecast_steps=1,model_name="final.onnx",overwrite_output=False)
        arr = np.asarray(window.controller.session.forecast)
        assert arr.shape == (1,3,1000,1000) and np.isfinite(arr).all()
        static = np.load(Path(input_folder)/"static_data.npy", mmap_mode="r")
        from core.dem_contract import matches_dem
        assert matches_dem(static,window.controller.session.grid_meta)
        section = ((480,500),(520,500))
        expected = np.asarray(static[0,500,480:521],dtype=np.float32)*8500
        for reload_result in (False,True):
            if reload_result:
                window.controller.load_forecast_result(Path(result["output_path"]))
            profile = window.controller.build_section_profile(1,*section)
            np.testing.assert_array_equal(profile["dem"],expected)
        data["verified_double_filled_section_samples"] = len(expected)
        data.update(ok=True,shape=list(arr.shape),providers=result["providers"],max_depth_m=float(arr[0,0].max()))
    except Exception:
        data["error"] = traceback.format_exc()
    Path(report).write_text(json.dumps(data,indent=2),encoding="utf8")
    return int(not data["ok"])
