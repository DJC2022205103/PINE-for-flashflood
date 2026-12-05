"""Preview the rainfall input without first running a flood simulation."""
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QSpinBox, QVBoxLayout

from core.hydrology import denormalize_rainfall
from core.rainfall_prepare import RAINFALL_MM_FILENAME
from settings import RAINFALL_FILENAME
from ui.components import HeatmapViewer
from ui.i18n import Dialog, Label, tr


class RainfallPreview(Dialog):
    def __init__(self, folder: Path, parent=None):
        super().__init__(parent)
        raw_path = folder / RAINFALL_MM_FILENAME
        self.raw_mm = raw_path.is_file()
        path = raw_path if self.raw_mm else folder / RAINFALL_FILENAME
        if not path.is_file():
            raise ValueError(tr("该流域尚未生成降雨数据。"))
        self.rain = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.rain.ndim != 3 or min(self.rain.shape) < 1:
            raise ValueError(tr("降雨数组应为三个维度：小时、行、列。"))
        self.total = None
        self.setWindowTitle(tr("降雨空间分布"))
        self.resize(700, 610)
        self.mode = QComboBox()
        self.mode.addItem("逐小时雨量")
        self.mode.addItem("全时段累计雨量")
        self.step = QSpinBox()
        self.step.setRange(1, self.rain.shape[0])
        self.step.setSuffix(f" / {self.rain.shape[0]}")
        row = QHBoxLayout()
        row.addWidget(self.mode)
        row.addWidget(Label("时次"))
        row.addWidget(self.step)
        row.addStretch()
        self.map = HeatmapViewer(folder.name)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.map, 1)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.step.valueChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        cumulative = self.mode.currentIndex() == 1
        self.step.setEnabled(not cumulative)
        if cumulative:
            if self.total is None:
                total = np.zeros(self.rain.shape[1:], dtype=np.float32)
                for frame in self.rain:
                    total += frame if self.raw_mm else denormalize_rainfall(frame)
                self.total = total
            field = self.total
        else:
            frame = self.rain[self.step.value() - 1]
            field = frame if self.raw_mm else denormalize_rainfall(frame)
        self.map.set_array(field, "mm", robust=False)
