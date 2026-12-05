from PyQt5.QtCore import Qt, QDate, QDateTime, QTime, QSignalBlocker
from PyQt5.QtGui import QIcon, QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QShortcut,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app_info import WINDOW_TITLE
from app_runtime.paths import (
    EXAMPLES_DIR,
    ICON_PATH,
    TEMP_DIR,
)
from settings import DEFAULT_FORECAST_STEPS
from core.controller import AppController
from ui.components import HeatmapViewer, LogTextEdit, SectionFrame
from ui.dialogs import StaticDataManagerDialog
from ui.i18n import (
    DEFAULT_LANGUAGE,
    LANG_EN,
    LANG_ZH,
    FileDialog as QFileDialog,
    Label as QLabel,
    MessageBox as QMessageBox,
    current_language,
    retranslate_all_windows,
    retranslate_widget_tree,
    set_language,
)
from ui.image_export_dialog import ImageExportDialog
from ui.main_window_parts import (
    DataPreparationMixin,
    ForecastExecutionMixin,
    ResultInteractionMixin,
)
from ui.task_runner import DataPrepareWorker, ForecastWorker


def _build_dem_fill_controls() -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    layout.addWidget(QLabel("DEM 填洼"))
    layout.addWidget(QLabel("四邻域填洼 → Whitebox 填洼"))
    layout.addStretch(1)
    return layout


EXISTING_BASIN_NAME_TOOLTIP = (
    "更新已有流域时，只填写流域名称并留空经纬度，即可复用原有位置重新生成静态数据。"
)
REGENERATE_STATIC_TOOLTIP = (
    "已有流域只填名称即可复用原位置，重新生成双填洼静态数据。"
)


class MainWindow(
    DataPreparationMixin,
    ForecastExecutionMixin,
    ResultInteractionMixin,
    QMainWindow,
):
    def __init__(self) -> None:
        super().__init__()
        self.controller = AppController()
        self._current_frame = None
        self._global_ranges = None
        self._global_ranges_coverage_percent = None
        self._current_step_index = 1
        self._tool_mode = "none"
        self._selected_point = None
        self._current_section_points = None
        self._section_points = []
        self._section_dialog = None
        self._section_flow_dialog = None
        self._image_export_dialog = None
        self._point_dialog = None
        self._suppress_step_auto_display = False
        self._section_display_mode = "balanced"
        self._last_section_shortcut_key = None
        self._last_section_shortcut_time = 0.0
        self._prepare_thread = None
        self._prepare_worker = None
        self._prepare_success_handler = None
        self._forecast_thread = None
        self._forecast_worker = None
        self._forecast_total_cases = 0
        self.setWindowTitle(WINDOW_TITLE)
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        area = QApplication.primaryScreen().availableGeometry()
        width, height = max(1, area.width() - 16), max(1, area.height() - 48)
        self.setMinimumSize(min(1180, width), min(760, height))
        self.resize(min(1500, width), min(1170, height))
        self._build_ui()
        self._install_section_display_shortcuts()
        self._load_model_options()
        self._update_task_execution_controls()
        self._append_startup_info()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header_bar = QWidget()
        header_bar.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header_bar)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)
        self.header_label = QLabel(WINDOW_TITLE)
        self.header_label.setObjectName("TitleLabel")
        self.language_label = QLabel("语言")
        self.language_label.setObjectName("LanguageLabel")
        self.language_combo = QComboBox()
        self.language_combo.setObjectName("LanguageSelector")
        self.language_combo.addItem("English", LANG_EN)
        self.language_combo.addItem("中文", LANG_ZH)
        selected_language = self.language_combo.findData(current_language())
        if selected_language >= 0:
            self.language_combo.setCurrentIndex(selected_language)
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        header_layout.addWidget(self.header_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self.language_label)
        header_layout.addWidget(self.language_combo)
        layout.addWidget(header_bar)

        config_frame = SectionFrame("模型配置")
        config_layout = QGridLayout()
        config_layout.setHorizontalSpacing(10)
        config_layout.setVerticalSpacing(10)

        self.model_combo = QComboBox()
        self.execution_combo = QComboBox()
        self.execution_combo.addItem("自动选择（推荐）", "auto")
        self.execution_combo.addItem("仅 CPU", "cpu")
        self.execution_combo.addItem("仅 GPU", "gpu")
        self.execution_combo.addItem("TensorRT（首次较慢）", "trt")

        self.input_path_edit = QLineEdit()
        self.input_path_edit.setPlaceholderText("可输入多个文件夹，用英文分号 ; 分隔")
        self.input_path_edit.textChanged.connect(self._update_task_execution_controls)

        self.forecast_steps_spin = QSpinBox()
        self.forecast_steps_spin.setRange(1, 500)
        self.forecast_steps_spin.setValue(DEFAULT_FORECAST_STEPS)

        self.task_execution_combo = QComboBox()
        self.task_execution_combo.addItem("串行计算", "serial")
        self.task_execution_combo.addItem("并行计算", "parallel")
        self.task_execution_combo.currentIndexChanged.connect(self._update_task_execution_controls)
        self.max_workers_spin = QSpinBox()
        self.max_workers_spin.setRange(1, 16)
        self.max_workers_spin.setValue(2)

        self.browse_btn = QPushButton("选择输入文件夹")
        self.browse_btn.clicked.connect(self.browse_input)
        self.select_all_inputs_btn = QPushButton("选择所有文件夹")
        self.select_all_inputs_btn.clicked.connect(self.select_all_input_folders)
        self.preview_data_btn = QPushButton("展示数据")
        self.preview_data_btn.clicked.connect(self.show_input_data_preview)

        self.run_btn = QPushButton("开始预测")
        self.run_btn.clicked.connect(self.run_forecast)
        self.import_result_btn = QPushButton("导入已有结果")
        self.import_result_btn.clicked.connect(self.import_forecast_result)
        self.image_export_btn = QPushButton("图片导出")
        self.image_export_btn.clicked.connect(self.open_image_export_dialog)
        self.auto_export_geotiff_check = QCheckBox("输出 tif")
        self.auto_export_geotiff_check.setToolTip("预测完成后自动输出所有时段的水深和流速 tif")
        self.overwrite_result_check = QCheckBox("结果覆盖")
        self.overwrite_result_check.setChecked(True)
        self.overwrite_result_check.setToolTip("勾选后同一流域重复预测会覆盖原结果；取消勾选则新建带序号的结果文件夹")

        self.progress_label = QLabel("预测进度：未开始")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)

        config_layout.addWidget(QLabel("模型选择"), 0, 0)
        config_layout.addWidget(self.model_combo, 0, 1, 1, 3)
        config_layout.addWidget(QLabel("计算设备"), 1, 0)
        config_layout.addWidget(self.execution_combo, 1, 1, 1, 3)
        config_layout.addWidget(QLabel("输入数据文件夹"), 2, 0)
        config_layout.addWidget(self.input_path_edit, 2, 1)
        input_button_layout = QHBoxLayout()
        input_button_layout.setContentsMargins(0, 0, 0, 0)
        input_button_layout.addWidget(self.browse_btn)
        input_button_layout.addWidget(self.select_all_inputs_btn)
        config_layout.addLayout(input_button_layout, 2, 2)
        config_layout.addWidget(self.preview_data_btn, 2, 3)
        config_layout.addWidget(QLabel("预测步数"), 3, 0)
        config_layout.addWidget(self.forecast_steps_spin, 3, 1)
        action_layout = QHBoxLayout()
        action_layout.addWidget(self.run_btn)
        action_layout.addWidget(self.import_result_btn)
        action_layout.addWidget(self.image_export_btn)
        config_layout.addLayout(action_layout, 3, 2, 1, 2)
        config_layout.addWidget(QLabel("多任务计算方式"), 4, 0)
        config_layout.addWidget(self.task_execution_combo, 4, 1)
        task_options_layout = QHBoxLayout()
        task_options_layout.setContentsMargins(0, 0, 0, 0)
        task_options_layout.addWidget(QLabel("最大并发数"))
        task_options_layout.addWidget(self.max_workers_spin)
        task_options_layout.addWidget(self.auto_export_geotiff_check)
        task_options_layout.addWidget(self.overwrite_result_check)
        task_options_layout.addStretch(1)
        config_layout.addLayout(task_options_layout, 4, 2, 1, 2)
        config_layout.addWidget(self.progress_label, 5, 0)
        config_layout.addWidget(self.progress_bar, 5, 1, 1, 3)
        config_frame.set_content_layout(config_layout)

        prepare_frame = self._build_data_prepare_frame()
        top_layout = QHBoxLayout()
        top_layout.setSpacing(12)
        top_layout.addWidget(config_frame, 1)
        top_layout.addWidget(prepare_frame, 1)
        layout.addLayout(top_layout)

        viewer_frame = SectionFrame("结果展示")
        viewer_layout = QVBoxLayout()

        time_control = QHBoxLayout()
        self.display_step_spin = QSpinBox()
        self.display_step_spin.setRange(1, 1)
        self.display_step_spin.valueChanged.connect(self._on_display_step_changed)
        self.display_btn = QPushButton("显示该时刻")
        self.display_btn.clicked.connect(self.show_selected_step)
        self.point_query_btn = QPushButton("查询点值")
        self.point_query_btn.setCheckable(True)
        self.point_query_btn.clicked.connect(self.toggle_point_query_mode)
        self.section_btn = QPushButton("绘制断面")
        self.section_btn.setCheckable(True)
        self.section_btn.clicked.connect(self.toggle_section_mode)
        self.color_mode_combo = QComboBox()
        self.color_mode_combo.addItem("按当前时刻自动着色", "per_step")
        self.color_mode_combo.addItem("按全时序统一色标", "global")
        self.color_mode_combo.currentIndexChanged.connect(self._refresh_current_frame_view)
        self.color_coverage_spin = QDoubleSpinBox()
        self.color_coverage_spin.setRange(1.0, 100.0)
        self.color_coverage_spin.setDecimals(1)
        self.color_coverage_spin.setSingleStep(1.0)
        self.color_coverage_spin.setSuffix("%")
        self.color_coverage_spin.setValue(96.0)
        self.color_coverage_spin.setKeyboardTracking(False)
        self.color_coverage_spin.valueChanged.connect(self._on_color_coverage_changed)
        self.max_depth_label = QLabel("最大水深：-")
        self.max_velocity_label = QLabel("最大流速：-")
        self.pick_info_label = QLabel("鼠标位置：-")

        time_control.addWidget(QLabel("时刻编号"))
        time_control.addWidget(self.display_step_spin)
        time_control.addWidget(self.display_btn)
        time_control.addSpacing(12)
        time_control.addWidget(QLabel("色标模式"))
        time_control.addWidget(self.color_mode_combo)
        time_control.addSpacing(8)
        time_control.addWidget(QLabel("色标覆盖率"))
        time_control.addWidget(self.color_coverage_spin)
        time_control.addSpacing(12)
        time_control.addWidget(self.max_depth_label)
        time_control.addSpacing(12)
        time_control.addWidget(self.max_velocity_label)
        time_control.addSpacing(12)
        time_control.addWidget(self.pick_info_label)
        time_control.addStretch(1)
        viewer_layout.addLayout(time_control)

        point_control = QHBoxLayout()
        self.point_lon_edit = QLineEdit()
        self.point_lon_edit.setPlaceholderText("点位经度")
        self.point_lat_edit = QLineEdit()
        self.point_lat_edit.setPlaceholderText("点位纬度")
        for edit in (self.point_lon_edit, self.point_lat_edit):
            edit.setMaximumWidth(120)
        self.query_lonlat_point_btn = QPushButton("按经纬度查询点值")
        self.query_lonlat_point_btn.clicked.connect(self.query_point_from_lonlat)
        self.point_hydrograph_btn = QPushButton("绘制水位过程线")
        self.point_hydrograph_btn.clicked.connect(self.show_point_hydrograph)
        self.save_point_btn = QPushButton("保存点位")
        self.save_point_btn.clicked.connect(self.save_point_definition)
        self.open_point_btn = QPushButton("导入点位")
        self.open_point_btn.clicked.connect(self.open_point_definition)

        point_control.addWidget(self.point_query_btn)
        point_control.addWidget(QLabel("点位经纬度"))
        point_control.addWidget(self.point_lon_edit)
        point_control.addWidget(self.point_lat_edit)
        point_control.addWidget(self.query_lonlat_point_btn)
        point_control.addWidget(self.point_hydrograph_btn)
        point_control.addWidget(self.save_point_btn)
        point_control.addWidget(self.open_point_btn)
        point_control.addStretch(1)
        viewer_layout.addLayout(point_control)

        section_control = QHBoxLayout()
        self.section_start_lon_edit = QLineEdit()
        self.section_start_lon_edit.setPlaceholderText("起点经度")
        self.section_start_lat_edit = QLineEdit()
        self.section_start_lat_edit.setPlaceholderText("起点纬度")
        self.section_end_lon_edit = QLineEdit()
        self.section_end_lon_edit.setPlaceholderText("终点经度")
        self.section_end_lat_edit = QLineEdit()
        self.section_end_lat_edit.setPlaceholderText("终点纬度")
        for edit in (
            self.section_start_lon_edit,
            self.section_start_lat_edit,
            self.section_end_lon_edit,
            self.section_end_lat_edit,
        ):
            edit.setMaximumWidth(120)

        self.draw_lonlat_section_btn = QPushButton("按经纬度绘制断面")
        self.draw_lonlat_section_btn.clicked.connect(self.draw_section_from_lonlat)
        self.save_section_btn = QPushButton("保存断面")
        self.save_section_btn.clicked.connect(self.save_section_definition)
        self.open_section_btn = QPushButton("打开断面")
        self.open_section_btn.clicked.connect(self.open_section_definition)
        self.section_flow_btn = QPushButton("断面流量过程")
        self.section_flow_btn.clicked.connect(self.show_section_flow_process)

        section_control.addWidget(self.section_btn)
        section_control.addWidget(QLabel("断面经纬度"))
        section_control.addWidget(self.section_start_lon_edit)
        section_control.addWidget(self.section_start_lat_edit)
        section_control.addWidget(QLabel("→"))
        section_control.addWidget(self.section_end_lon_edit)
        section_control.addWidget(self.section_end_lat_edit)
        section_control.addWidget(self.draw_lonlat_section_btn)
        section_control.addWidget(self.save_section_btn)
        section_control.addWidget(self.open_section_btn)
        section_control.addWidget(self.section_flow_btn)
        section_control.addStretch(1)
        viewer_layout.addLayout(section_control)

        image_layout = QHBoxLayout()
        self.depth_viewer = HeatmapViewer("水深结果图")
        self.velocity_viewer = HeatmapViewer("流速结果图")
        self.depth_viewer.set_click_callback(self.handle_image_click)
        self.velocity_viewer.set_click_callback(self.handle_image_click)
        self.depth_viewer.set_hover_callback(self.handle_image_hover)
        self.velocity_viewer.set_hover_callback(self.handle_image_hover)
        self.depth_viewer.set_manual_scale_callback(self._on_manual_scale_changed)
        self.velocity_viewer.set_manual_scale_callback(self._on_manual_scale_changed)
        self.depth_viewer.set_zoom_callback(self._sync_heatmap_zoom)
        self.velocity_viewer.set_zoom_callback(self._sync_heatmap_zoom)
        self.depth_viewer.set_pan_callback(self._sync_heatmap_pan)
        self.velocity_viewer.set_pan_callback(self._sync_heatmap_pan)
        image_layout.addWidget(self.depth_viewer)
        image_layout.addWidget(self.velocity_viewer)
        viewer_layout.addLayout(image_layout)

        viewer_frame.set_content_layout(viewer_layout)
        layout.addWidget(viewer_frame, 1)

        self.log_view = LogTextEdit()
        self.log_view.setVisible(False)
        retranslate_widget_tree(self)

    def _on_language_changed(self, *args) -> None:
        language = str(self.language_combo.currentData() or DEFAULT_LANGUAGE)
        if language == current_language():
            return
        set_language(language)
        retranslate_all_windows()
        self._update_coordinate_mode_labels()
        self.update()

    def _install_section_display_shortcuts(self) -> None:
        self._section_true_shortcut = QShortcut(QKeySequence("T, T"), self)
        self._section_true_shortcut.setContext(Qt.WindowShortcut)
        self._section_true_shortcut.activated.connect(lambda: self._apply_section_display_mode("true"))

        self._section_balanced_shortcut = QShortcut(QKeySequence("S, S"), self)
        self._section_balanced_shortcut.setContext(Qt.WindowShortcut)
        self._section_balanced_shortcut.activated.connect(lambda: self._apply_section_display_mode("balanced"))

    def _build_data_prepare_frame(self) -> SectionFrame:
        frame = SectionFrame("数据准备")
        form = QGridLayout()
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(6)

        def unit_label(text: str) -> QLabel:
            label = QLabel(text)
            label.setFixedWidth(16)
            label.setAlignment(Qt.AlignCenter)
            return label

        self.prepare_basin_name_edit = QLineEdit()
        self.prepare_basin_name_edit.setPlaceholderText("流域名称")
        self.prepare_basin_name_edit.setToolTip(EXISTING_BASIN_NAME_TOOLTIP)
        self.prepare_coordinate_mode_combo = QComboBox()
        self.prepare_coordinate_mode_combo.addItem("经纬度作为流域出口", "outlet")
        self.prepare_coordinate_mode_combo.addItem("经纬度作为中心点", "center")
        self.prepare_coordinate_mode_combo.currentIndexChanged.connect(self._update_coordinate_mode_labels)
        self.prepare_window_alignment_combo = QComboBox()
        self.prepare_window_alignment_combo.addItem("流域居中", "center")
        self.prepare_window_alignment_combo.addItem("靠上", "top")
        self.prepare_window_alignment_combo.addItem("靠下", "bottom")
        self.prepare_window_alignment_combo.addItem("靠左", "left")
        self.prepare_window_alignment_combo.addItem("靠右", "right")
        self.prepare_window_alignment_combo.addItem("左上", "top_left")
        self.prepare_window_alignment_combo.addItem("左下", "bottom_left")
        self.prepare_window_alignment_combo.addItem("右上", "top_right")
        self.prepare_window_alignment_combo.addItem("右下", "bottom_right")
        self.prepare_lon_label = QLabel()
        self.prepare_lat_label = QLabel()

        self.prepare_lon_deg_edit = QLineEdit()
        self.prepare_lon_min_edit = QLineEdit()
        self.prepare_lon_sec_edit = QLineEdit()
        self.prepare_lat_deg_edit = QLineEdit()
        self.prepare_lat_min_edit = QLineEdit()
        self.prepare_lat_sec_edit = QLineEdit()

        coord_edits = (
            self.prepare_lon_deg_edit,
            self.prepare_lon_min_edit,
            self.prepare_lon_sec_edit,
            self.prepare_lat_deg_edit,
            self.prepare_lat_min_edit,
            self.prepare_lat_sec_edit,
        )
        for edit in coord_edits:
            edit.setMaximumWidth(52)
        self.prepare_lon_deg_edit.setMaximumWidth(96)
        self.prepare_lat_deg_edit.setMaximumWidth(96)
        self.prepare_lon_deg_edit.setPlaceholderText("度")
        self.prepare_lon_min_edit.setPlaceholderText("分")
        self.prepare_lon_sec_edit.setPlaceholderText("秒")
        self.prepare_lat_deg_edit.setPlaceholderText("度")
        self.prepare_lat_min_edit.setPlaceholderText("分")
        self.prepare_lat_sec_edit.setPlaceholderText("秒")

        self.prepare_static_btn = QPushButton("生成静态数据")
        self.prepare_static_btn.setToolTip(REGENERATE_STATIC_TOOLTIP)
        self.prepare_static_btn.clicked.connect(self.prepare_static_dataset)
        self.manage_static_btn = QPushButton("管理静态数据")
        self.manage_static_btn.setObjectName("SecondaryButton")
        self.manage_static_btn.clicked.connect(self.open_static_data_manager)
        self.prepare_precision_combo = QComboBox()
        self.prepare_precision_combo.addItem("fp16", "fp16")
        self.prepare_precision_combo.addItem("fp32", "fp32")
        fill_action_layout = _build_dem_fill_controls()

        self.prepare_rain_method_combo = QComboBox()
        self.prepare_rain_method_combo.addItem("时段降雨量序列", "list")
        self.prepare_rain_method_combo.addItem("全球格点降雨（ERA5 / Open-Meteo / MET Norway）", "online")
        self.prepare_rain_method_combo.addItem("NOAA Stage IV（美国历史格点）", "stage4")
        self.prepare_rain_method_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.prepare_rain_method_combo.setMinimumContentsLength(16)
        self.prepare_rain_method_combo.view().setMinimumWidth(self.prepare_rain_method_combo.fontMetrics().horizontalAdvance("Global gridded rainfall (ERA5 / Open-Meteo / MET Norway)") + 36)
        self.static_source = QComboBox()
        from services.dem_sources import SOURCES
        for key, label in SOURCES.items():
            self.static_source.addItem(label, key)
        self.prepare_rain_method_combo.currentIndexChanged.connect(self._update_rain_prepare_mode)

        self.prepare_rain_list_edit = QLineEdit()
        self.prepare_rain_list_edit.setPlaceholderText("输入逐小时雨量，支持空格、逗号或分号分隔")
        self.prepare_rain_btn = QPushButton("生成降雨数据")
        self.prepare_rain_btn.clicked.connect(self.prepare_rainfall_dataset)
        self.preview_rain_btn = QPushButton("查看降雨分布")
        self.preview_rain_btn.setObjectName("SecondaryButton")
        self.preview_rain_btn.clicked.connect(self.open_rainfall_preview)
        self.rain_params_stack = QStackedWidget()
        self.rain_params_stack.addWidget(self._build_rain_list_page())
        self.rain_params_stack.addWidget(self._build_forecast_time_page())

        form.addWidget(QLabel("流域名称"), 0, 0)
        form.addWidget(self.prepare_basin_name_edit, 0, 1, 1, 4)
        form.addWidget(self.prepare_coordinate_mode_combo, 0, 5, 1, 4)
        form.addWidget(self.prepare_lon_label, 1, 0)
        form.addWidget(self.prepare_lon_deg_edit, 1, 1)
        form.addWidget(unit_label("度"), 1, 2)
        form.addWidget(self.prepare_lon_min_edit, 1, 3)
        form.addWidget(unit_label("分"), 1, 4)
        form.addWidget(self.prepare_lon_sec_edit, 1, 5)
        form.addWidget(unit_label("秒"), 1, 6)
        form.addWidget(QLabel("结果精度"), 1, 7)
        form.addWidget(self.prepare_precision_combo, 1, 8)
        form.addWidget(self.prepare_lat_label, 2, 0)
        form.addWidget(self.prepare_lat_deg_edit, 2, 1)
        form.addWidget(unit_label("度"), 2, 2)
        form.addWidget(self.prepare_lat_min_edit, 2, 3)
        form.addWidget(unit_label("分"), 2, 4)
        form.addWidget(self.prepare_lat_sec_edit, 2, 5)
        form.addWidget(unit_label("秒"), 2, 6)
        form.addWidget(QLabel("降雨来源"), 2, 7)
        form.addWidget(self.prepare_rain_method_combo, 2, 8)
        form.addWidget(QLabel("出口窗口"), 3, 0)
        form.addWidget(self.prepare_window_alignment_combo, 3, 1, 1, 8)
        form.addLayout(fill_action_layout, 4, 0, 1, 9)
        static_action_layout = QHBoxLayout()
        static_action_layout.setContentsMargins(0, 0, 0, 0)
        static_action_layout.setSpacing(6)
        static_action_layout.addWidget(QLabel("下垫面数据源"))
        static_action_layout.addWidget(self.static_source)
        static_action_layout.addWidget(self.prepare_static_btn)
        static_action_layout.addWidget(self.manage_static_btn)
        static_action_layout.addStretch(1)
        form.addLayout(static_action_layout, 5, 0, 1, 9)

        rain_action_layout = QHBoxLayout()
        rain_action_layout.setContentsMargins(0, 0, 0, 0)
        rain_action_layout.setSpacing(6)
        rain_action_layout.addWidget(self.rain_params_stack, 1)
        rain_action_layout.addWidget(self.prepare_rain_btn, 0, Qt.AlignBottom)
        form.addLayout(rain_action_layout, 6, 0, 1, 9)
        form.addWidget(self.preview_rain_btn, 7, 0, 1, 9, Qt.AlignRight)

        frame.set_content_layout(form)
        self._update_coordinate_mode_labels()
        self._update_rain_prepare_mode()
        return frame

    def open_rainfall_preview(self) -> None:
        from pathlib import Path
        from core.static_prepare import sanitize_basin_name
        from ui.rainfall_preview import RainfallPreview

        name = self.prepare_basin_name_edit.text().strip()
        try:
            if name:
                folder = EXAMPLES_DIR / sanitize_basin_name(name)
            else:
                selected = QFileDialog.getExistingDirectory(self, "选择输入文件夹", str(EXAMPLES_DIR))
                if not selected:
                    return
                folder = Path(selected)
            dialog = RainfallPreview(folder, self)
            try:
                dialog.exec_()
            finally:
                dialog.setParent(None)
                dialog.deleteLater()
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "降雨空间分布", str(exc))

    def _build_forecast_time_page(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        from ui.hour_edit import HourSectionEdit
        self.rain_start, self.rain_end = HourSectionEdit(), HourSectionEdit()
        for label, full_name, editor in [("UTC", "开始 (UTC)", self.rain_start),
                                         ("至（不含）", "结束（不含，UTC）", self.rain_end)]:
            editor.setTimeSpec(Qt.UTC)
            editor.setDisplayFormat("yyyy-MM-dd HH':00'")
            editor.setCalendarPopup(True)
            editor.setKeyboardTracking(False)
            caption = QLabel(label)
            caption.setBuddy(editor)
            editor.setAccessibleName(full_name)
            editor.setToolTip(full_name)
            row.addWidget(caption)
            row.addWidget(editor, 1)
        now = QDateTime.currentDateTimeUtc()
        now.setTime(QTime(now.time().hour(), 0))
        self.rain_start.setMinimumDateTime(QDateTime(QDate(1940, 1, 1), QTime(0, 0), Qt.UTC))
        self.rain_start.setDateTime(now)
        self.rain_start.dateTimeChanged.connect(self._sync_rain_window)
        self.forecast_steps_spin.valueChanged.connect(self._sync_rain_window)
        self.rain_end.dateTimeChanged.connect(self._on_rain_end_changed)
        self._sync_rain_window()
        return page

    def _sync_rain_window(self, *args) -> None:
        with QSignalBlocker(self.rain_end):
            start = self.rain_start.dateTime()
            self.rain_end.setDateTimeRange(start.addSecs(3600), start.addSecs(self.forecast_steps_spin.maximum()*3600))
            self.rain_end.setDateTime(start.addSecs(self.forecast_steps_spin.value()*3600))

    def _on_rain_end_changed(self, end) -> None:
        self.forecast_steps_spin.setValue(self.rain_start.dateTime().secsTo(end) // 3600)

    def _build_rain_list_page(self) -> QWidget:
        page = QWidget()
        layout = QGridLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(6)
        layout.setAlignment(Qt.AlignBottom)
        layout.setVerticalSpacing(6)
        layout.addWidget(QLabel("雨量序列"), 0, 0)
        layout.addWidget(self.prepare_rain_list_edit, 0, 1)
        return page

    def _append_startup_info(self) -> None:
        self.log_view.append_line(f"{WINDOW_TITLE}已启动。")
        self.log_view.append_line("输入数据为文件夹格式，文件夹下默认包含 static_data.npy、rainfall.npy；static_data.npy 为 13 通道，第 13 通道是 TWI。")
        self.log_view.append_line("水文水动力代理模型根据静态地形和逐小时降雨预测水深和流速。")
        self.log_view.append_line("GPU 不需要手动填写路径。推荐使用“自动选择”，软件会在可用时自动启用 CUDA；TensorRT 首次运行会编译缓存。")
        self.log_view.append_line("断面图默认使用静态特征第 1 个通道作为 DEM。")

    def _load_model_options(self) -> None:
        self.model_combo.clear()
        models = self.controller.list_models()
        for model_name in models:
            self.model_combo.addItem(model_name)
        if models:
            self.controller.set_model_by_name(models[0])
            self.log_view.append_line(f"已检索到 {len(models)} 个模型文件。")
        else:
            self.log_view.append_line("models 文件夹中未发现 .onnx 模型文件。")



    def _update_task_execution_controls(self, *args) -> None:
        is_multi_task = self._current_input_count() > 1
        self.task_execution_combo.setEnabled(is_multi_task)
        self.max_workers_spin.setEnabled(is_multi_task and self.task_execution_combo.currentData() == "parallel")















































    def _set_busy(self, busy: bool, progress_text: str, indeterminate: bool = False) -> None:
        self.model_combo.setEnabled(not busy)
        self.execution_combo.setEnabled(not busy)
        self.input_path_edit.setEnabled(not busy)
        self.browse_btn.setEnabled(not busy)
        self.select_all_inputs_btn.setEnabled(not busy)
        self.preview_data_btn.setEnabled(not busy)
        self.forecast_steps_spin.setEnabled(not busy)
        is_multi_task = self._current_input_count() > 1
        self.task_execution_combo.setEnabled((not busy) and is_multi_task)
        self.max_workers_spin.setEnabled((not busy) and is_multi_task and self.task_execution_combo.currentData() == "parallel")
        self.run_btn.setEnabled(not busy)
        self.import_result_btn.setEnabled(not busy)
        self.image_export_btn.setEnabled(not busy)
        self.auto_export_geotiff_check.setEnabled(not busy)
        self.overwrite_result_check.setEnabled(not busy)
        self.prepare_basin_name_edit.setEnabled(not busy)
        self.prepare_coordinate_mode_combo.setEnabled(not busy)
        self.prepare_window_alignment_combo.setEnabled((not busy) and self._selected_coordinate_mode() == "outlet")
        self.prepare_lon_deg_edit.setEnabled(not busy)
        self.prepare_lon_min_edit.setEnabled(not busy)
        self.prepare_lon_sec_edit.setEnabled(not busy)
        self.prepare_lat_deg_edit.setEnabled(not busy)
        self.prepare_lat_min_edit.setEnabled(not busy)
        self.prepare_lat_sec_edit.setEnabled(not busy)
        self.prepare_precision_combo.setEnabled(not busy)
        self.prepare_static_btn.setEnabled(not busy)
        self.static_source.setEnabled(not busy)
        self.manage_static_btn.setEnabled(not busy)
        self.prepare_rain_method_combo.setEnabled(not busy)
        self.prepare_rain_btn.setEnabled(not busy)
        self.preview_rain_btn.setEnabled(not busy)
        self.rain_params_stack.setEnabled(not busy)
        if busy:
            self.prepare_rain_list_edit.setEnabled(False)
        else:
            self._update_rain_prepare_mode()
        self.display_btn.setEnabled(not busy)
        self.point_query_btn.setEnabled(not busy)
        has_grid = not busy and self.controller.last_grid_meta is not None
        has_ground = has_grid and self.controller.last_static is not None
        has_rain = not busy and self.controller.last_rainfall is not None
        self.section_btn.setEnabled(has_ground)
        self.query_lonlat_point_btn.setEnabled(has_grid)
        self.point_hydrograph_btn.setEnabled(has_ground and has_rain)
        self.save_point_btn.setEnabled(has_grid)
        self.open_point_btn.setEnabled(has_grid)
        self.draw_lonlat_section_btn.setEnabled(has_ground)
        self.save_section_btn.setEnabled(has_ground)
        self.open_section_btn.setEnabled(has_ground)
        self.section_flow_btn.setEnabled(has_grid and has_rain)
        self.color_mode_combo.setEnabled(not busy)
        manual_scale_enabled = self.depth_viewer.is_manual_scale_enabled() or self.velocity_viewer.is_manual_scale_enabled()
        self.color_coverage_spin.setEnabled((not busy) and (not manual_scale_enabled))
        self.progress_label.setText(progress_text)
        if busy and indeterminate:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setTextVisible(False)
        else:
            self._set_progress_determinate()
        if busy and not indeterminate:
            self.progress_bar.setValue(0)
        elif not busy and any(token in progress_text for token in ("已完成", "部分完成", "已导入")):
            self.progress_bar.setValue(100)
        elif not busy and "未开始" in progress_text:
            self.progress_bar.setValue(0)
        QApplication.processEvents()

    def keyPressEvent(self, event) -> None:
        if self._handle_section_display_shortcut(event.key()):
            event.accept()
            return
        if self._current_frame is not None and event.key() in (Qt.Key_Right, Qt.Key_Up):
            self._change_display_step(1)
            event.accept()
            return
        if self._current_frame is not None and event.key() in (Qt.Key_Left, Qt.Key_Down):
            self._change_display_step(-1)
            event.accept()
            return
        super().keyPressEvent(event)


    @staticmethod
    def _format_execution_mode(mode: str) -> str:
        mapping = {
            "auto": "自动选择",
            "cpu": "仅 CPU",
            "gpu": "仅 GPU",
            "trt": "TensorRT",
        }
        return mapping.get(mode, mode)

__all__ = [
    "AppController",
    "DataPrepareWorker",
    "DataPreparationMixin",
    "ForecastExecutionMixin",
    "ForecastWorker",
    "ImageExportDialog",
    "MainWindow",
    "QFileDialog",
    "QMessageBox",
    "ResultInteractionMixin",
    "StaticDataManagerDialog",
]
