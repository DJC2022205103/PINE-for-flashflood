import sys

from app_info import APP_ID
from app_runtime.environment import (
    configure_geospatial_runtime_environment,
    validate_project_runtime_location,
)
from app_runtime.paths import (
    ICON_PATH,
    STYLE_PATH,
    ensure_project_dirs,
)


def _read_qss() -> str:
    qss_path = STYLE_PATH
    return qss_path.read_text(encoding='utf-8') if qss_path.exists() else ''


def main() -> int:
    configure_geospatial_runtime_environment()
    if len(sys.argv) == 4 and sys.argv[1] == "--verify":
        from verify_release import verify
        return verify(*sys.argv[2:])

    try:
        from PyQt5.QtGui import QIcon
        from PyQt5.QtWidgets import QApplication
    except ImportError as exc:
        print('PyQt5 is not installed / 未安装 PyQt5，请先安装依赖后再运行。')
        print(exc)
        return 1

    app = QApplication(sys.argv)
    from ui.i18n import MessageBox as QMessageBox, initialize_language

    initialize_language()
    app.setApplicationName(APP_ID)
    from ui.main_window import MainWindow
    if ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(ICON_PATH)))
    qss = _read_qss()
    if qss:
        app.setStyleSheet(qss)

    runtime_ok, runtime_message = validate_project_runtime_location()
    if not runtime_ok:
        QMessageBox.critical(None, "运行位置错误", runtime_message)
        print(runtime_message)
        return 1

    ensure_project_dirs()

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
