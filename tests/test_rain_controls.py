import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from ui.main_window import MainWindow


class RainControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_button_runs_manual_worker_with_real_progress(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import numpy as np
        from PyQt5.QtCore import QEventLoop, QTimer
        from ui.i18n import tr
        window = MainWindow()
        self.addCleanup(window.close)
        window.prepare_basin_name_edit.setText("QA")
        window.prepare_lon_deg_edit.setText("-74")
        window.prepare_lat_deg_edit.setText("41")
        window.prepare_rain_list_edit.setText("0 12 3")
        events = []
        window.progress_bar.valueChanged.connect(lambda n:events.append((n,window.progress_bar.text())))
        with TemporaryDirectory() as tmp, patch("core.rainfall_prepare.EXAMPLES_DIR",Path(tmp)), \
                patch("ui.main_window_parts.data_preparation.QMessageBox.information"), \
                patch("ui.main_window_parts.data_preparation.QMessageBox.critical") as error:
            window.prepare_rain_btn.click()
            self.assertEqual(window.progress_bar.maximum(),100)
            loop = QEventLoop()
            window._prepare_thread.finished.connect(loop.quit)
            QTimer.singleShot(15000,loop.quit)
            loop.exec_()
            self.app.processEvents()
            error.assert_not_called()
            self.assertEqual([p for p,_ in events if p>0],[25,50,75,100])
            self.assertIn("1/3",next(label for pct,label in events if pct==25))
            self.assertEqual(window.progress_label.text(),tr("降雨数据已完成"))
            rain = np.load(Path(tmp)/"QA"/"rainfall_mm.npy")
            np.testing.assert_array_equal(rain[:,0,0],[0,12,3])

    def test_single_basin_submits_selected_utc_hours_and_manual_mode_is_unchanged(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.prepare_basin_name_edit.setText("QA")
        window.prepare_lon_deg_edit.setText("-74")
        window.prepare_lat_deg_edit.setText("41")
        window.prepare_rain_method_combo.setCurrentIndex(1)
        with patch.object(window, "_run_prepare_task", side_effect=lambda text,task,done,label:task(lambda p,s:None)), \
                patch("core.rainfall_prepare.online_rainfall") as online:
            window.prepare_rainfall_dataset()
            self.assertLess(online.call_args.args[3], online.call_args.args[4])
            self.assertTrue(window.rain_start.isEnabled() and window.rain_end.isEnabled())
            start = window.rain_start.dateTime().addYears(-70)
            window.rain_start.setDateTime(start)
            window.rain_end.setDateTime(start.addSecs(10800))
            self.assertEqual(window.forecast_steps_spin.value(),3)
            window.prepare_rainfall_dataset()
            self.assertEqual(online.call_args.args[3],start.toUTC().toPyDateTime().replace(tzinfo=timezone.utc))
            self.assertEqual((online.call_args.args[4]-online.call_args.args[3]).total_seconds(),10800)
            window.forecast_steps_spin.setValue(5)
            self.assertEqual(window.rain_end.dateTime(),start.addSecs(18000))
            window.prepare_rain_method_combo.setCurrentIndex(0)
            window.prepare_rain_list_edit.setText("3 5")
            with patch.object(window.controller,"prepare_rainfall_from_list") as manual:
                window.prepare_rainfall_dataset()
                self.assertEqual(manual.call_args.args[:2],("QA","3 5"))
            self.assertEqual(online.call_count,2)
