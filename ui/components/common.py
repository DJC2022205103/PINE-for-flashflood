import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QFrame, QGridLayout, QScrollArea, QTextEdit, QVBoxLayout, QWidget

from ui.components.colors import colorize_array, robust_color_range
from ui.i18n import Dialog as QDialog, Label as QLabel, tr

class LogTextEdit(QTextEdit):
    def __init__(self) -> None:
        super().__init__()
        self.setReadOnly(True)

    def append_line(self, text: str) -> None:
        self.append(tr(text))
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class SectionFrame(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("SectionFrame")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(12, 12, 12, 12)
        self._layout.setSpacing(8)
        title_label = QLabel(title)
        title_label.setObjectName("SectionTitle")
        self._layout.addWidget(title_label)

    def set_content_layout(self, layout) -> None:
        self._layout.addLayout(layout)


def _array_to_thumbnail(array: np.ndarray, max_side: int = 180) -> QPixmap:
    arr = np.asarray(array, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    height, width = arr.shape
    stride = max(1, int(np.ceil(max(height, width) / float(max_side))))
    if stride > 1:
        arr = arr[::stride, ::stride]
    rgb = colorize_array(arr, *robust_color_range(arr))
    image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image)


class DataPreviewDialog(QDialog):
    def __init__(
        self,
        title: str,
        static_layers: list[tuple[str, np.ndarray]],
        rainfall_frames: list[tuple[str, np.ndarray]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1180, 820)

        root = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setSpacing(14)

        container_layout.addWidget(self._build_grid_section("静态数据图层（已反归一化）", static_layers, columns=4))
        container_layout.addWidget(self._build_grid_section("降雨数据帧（已反归一化，单位 mm）", rainfall_frames, columns=4))
        container_layout.addStretch(1)

        scroll.setWidget(container)
        root.addWidget(scroll)

    def _build_grid_section(self, title: str, items: list[tuple[str, np.ndarray]], columns: int) -> SectionFrame:
        section = SectionFrame(title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(12)

        for index, (name, array) in enumerate(items):
            card = QWidget()
            layout = QVBoxLayout(card)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)

            arr = np.asarray(array, dtype=np.float32)
            label = QLabel(
                f"{name}\nmin={float(np.nanmin(arr)):.3f}, max={float(np.nanmax(arr)):.3f}"
            )
            label.setWordWrap(True)
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignCenter)
            image_label.setPixmap(_array_to_thumbnail(arr))
            image_label.setMinimumSize(180, 180)

            layout.addWidget(label)
            layout.addWidget(image_label)
            row = index // columns
            col = index % columns
            grid.addWidget(card, row, col)

        if not items:
            grid.addWidget(QLabel("暂无数据"), 0, 0)
        section.set_content_layout(grid)
        return section
