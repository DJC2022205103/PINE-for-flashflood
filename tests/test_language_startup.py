import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication
from ui import i18n
from ui.main_window import MainWindow


class LanguageStartupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = str(Path(tmp.name) / "prefs.ini")
        self.settings = QSettings(path, QSettings.IniFormat)
        scoped = patch.object(i18n, "QSettings", side_effect=lambda *_: QSettings(path, QSettings.IniFormat))
        scoped.start()
        self.addCleanup(scoped.stop)
        self.addCleanup(i18n.set_language, i18n.current_language(), persist=False)

    def test_first_launch_and_saved_choice(self):
        self.assertEqual(i18n.initialize_language(), i18n.LANG_EN)
        window = MainWindow()
        self.addCleanup(window.close)
        self.assertEqual(window.windowTitle(), "PINE | Flash Flood Simulator")
        self.assertEqual(window.header_label.text(), window.windowTitle())
        self.assertEqual(window.language_combo.currentData(), i18n.LANG_EN)
        self.assertFalse(self.settings.contains(i18n.SETTINGS_LANGUAGE_KEY))
        for choice in (i18n.LANG_ZH, i18n.LANG_EN):
            window.language_combo.setCurrentIndex(window.language_combo.findData(choice))
            self.assertEqual(i18n.initialize_language(), choice)
            self.settings.sync()
            self.assertEqual(self.settings.value(i18n.SETTINGS_LANGUAGE_KEY), choice)

    def test_invalid_preference_falls_back_to_english(self):
        for value in ("", "unknown"):
            self.settings.setValue(i18n.SETTINGS_LANGUAGE_KEY, value)
            self.settings.sync()
            self.assertEqual(i18n.initialize_language(), i18n.LANG_EN)
