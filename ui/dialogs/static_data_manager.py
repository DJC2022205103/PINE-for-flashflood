"""Dialog for inspecting and deleting generated static basin data."""

import shutil
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from app_runtime.paths import EXAMPLES_DIR
from settings import (
    GRID_METADATA_FILENAME,
    STATIC_DATA_FILENAME,
)
from ui.i18n import Dialog as QDialog, Label as QLabel, MessageBox as QMessageBox


class StaticDataManagerDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("管理静态数据")
        self.resize(640, 460)
        self._basins: list[dict] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        self.summary_label = QLabel()
        layout.addWidget(self.summary_label)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索流域名称")
        self.search_edit.textChanged.connect(self._refresh_list)
        layout.addWidget(self.search_edit)

        self.basin_list = QListWidget()
        self.basin_list.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(self.basin_list, 1)

        action_layout = QHBoxLayout()
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.clicked.connect(self.refresh)
        self.delete_btn = QPushButton("删除选中流域")
        self.delete_btn.clicked.connect(self.delete_selected_basin)
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.accept)
        action_layout.addWidget(self.refresh_btn)
        action_layout.addWidget(self.delete_btn)
        action_layout.addStretch(1)
        action_layout.addWidget(self.close_btn)
        layout.addLayout(action_layout)

        self.refresh()

    def refresh(self) -> None:
        EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        basins = []
        for folder in sorted((path for path in EXAMPLES_DIR.iterdir() if path.is_dir()), key=lambda p: p.name.lower()):
            static_path = folder / STATIC_DATA_FILENAME
            if not static_path.exists():
                continue
            meta_path = folder / GRID_METADATA_FILENAME
            meta_mtime = meta_path.stat().st_mtime if meta_path.exists() else 0
            basins.append(
                {
                    "name": folder.name,
                    "path": folder,
                    "static_path": static_path,
                    "meta_path": meta_path,
                    "updated": max(static_path.stat().st_mtime, meta_mtime),
                }
            )
        self._basins = basins
        self.summary_label.setText(f"已有静态数据流域数量：{len(self._basins)}")
        self._refresh_list()

    def _refresh_list(self) -> None:
        keyword = self.search_edit.text().strip().lower()
        self.basin_list.clear()
        matched_count = 0
        for basin in self._basins:
            if keyword and keyword not in basin["name"].lower():
                continue
            item = QListWidgetItem(f"{basin['name']}    {basin['path']}")
            item.setData(Qt.UserRole, basin)
            self.basin_list.addItem(item)
            matched_count += 1
        if keyword:
            self.summary_label.setText(f"已有静态数据流域数量：{len(self._basins)}，搜索匹配：{matched_count}")
        else:
            self.summary_label.setText(f"已有静态数据流域数量：{len(self._basins)}")

    def delete_selected_basin(self) -> None:
        item = self.basin_list.currentItem()
        if item is None:
            QMessageBox.information(self, "管理静态数据", "请先选择一个流域。")
            return
        basin = item.data(Qt.UserRole)
        basin_name = basin["name"]
        basin_path = Path(basin["path"])
        static_path = Path(basin["static_path"])
        meta_path = Path(basin["meta_path"])
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定删除流域“{basin_name}”的静态数据吗？\n\n{static_path}\n{meta_path}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            for file_path in (static_path, meta_path):
                if file_path.exists():
                    file_path.unlink()
            if basin_path.exists() and not any(basin_path.iterdir()):
                shutil.rmtree(basin_path)
        except Exception as exc:
            QMessageBox.critical(self, "删除失败", str(exc))
            return
        QMessageBox.information(self, "删除完成", f"已删除流域静态数据：{basin_name}")
        self.refresh()


__all__ = ["StaticDataManagerDialog"]
