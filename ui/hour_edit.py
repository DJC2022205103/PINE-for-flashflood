from PyQt5.QtCore import QEvent
from PyQt5.QtWidgets import QDateTimeEdit


class HourSectionEdit(QDateTimeEdit):
    """Wheel steps apply to the digits under the pointer, not the last selection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._remainder = 0
        self._wheel_section = None
        self.lineEdit().installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and obj is self.lineEdit():
            self.wheelEvent(event)
            return True
        return super().eventFilter(obj, event)

    def wheelEvent(self, event):
        edit = self.lineEdit()
        pos = edit.mapFromGlobal(event.globalPos())
        index = edit.cursorPositionAt(pos)
        groups = [(0, 4, self.YearSection), (5, 7, self.MonthSection),
                  (8, 10, self.DaySection), (11, 13, self.HourSection)]
        section = next((s for a, b, s in groups if a <= index <= b), None)
        if section is None or not edit.rect().contains(pos) or not self.isEnabled():
            event.ignore()
            return
        if section != self._wheel_section:
            self._remainder = 0
            self._wheel_section = section
        self._remainder += event.angleDelta().y()
        steps = int(self._remainder / 120)
        self._remainder -= 120 * steps
        if steps:
            value = self.dateTime()
            value = {self.YearSection: value.addYears, self.MonthSection: value.addMonths,
                     self.DaySection: value.addDays, self.HourSection: lambda n: value.addSecs(n * 3600)}[section](steps)
            if value.isValid():
                self.setDateTime(max(self.minimumDateTime(), min(self.maximumDateTime(), value)))
                self.setSelectedSection(section)
        event.accept()
