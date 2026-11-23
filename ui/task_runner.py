"""Small QObject adapters for executing application tasks on QThreads."""

from PyQt5.QtCore import QObject, pyqtSignal


class DataPrepareWorker(QObject):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, task, report_progress=False) -> None:
        super().__init__()
        self._task = task
        self._report_progress = report_progress

    def run(self) -> None:
        try:
            result = self._task(self.progress.emit) if self._report_progress else self._task()
        except Exception as exc:
            self.failed.emit(exc)
        else:
            self.finished.emit(result)


class ForecastWorker(QObject):
    finished = pyqtSignal(tuple)
    failed = pyqtSignal(object)
    log_line = pyqtSignal(str)
    batch_progress = pyqtSignal(int, int, str, int, int)
    parallel_progress = pyqtSignal(int, int, dict)

    def __init__(self, task) -> None:
        super().__init__()
        self._task = task

    def run(self) -> None:
        try:
            result = self._task(self.batch_progress.emit, self.parallel_progress.emit)
        except Exception as exc:
            self.failed.emit(exc)
        else:
            self.finished.emit(result)


__all__ = ["DataPrepareWorker", "ForecastWorker"]
