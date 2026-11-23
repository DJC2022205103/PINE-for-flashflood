from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

from PyQt5.QtCore import QLocale, QSettings, Qt
from PyQt5.QtWidgets import (
    QAbstractButton,
    QAction,
    QComboBox,
    QDialog as _QDialog,
    QFileDialog as _QFileDialog,
    QGroupBox,
    QInputDialog as _QInputDialog,
    QLabel as _QLabel,
    QLineEdit,
    QMessageBox as _QMessageBox,
    QSpinBox,
    QDoubleSpinBox,
    QTabWidget,
    QWidget,
)


LANG_ZH = "zh_CN"
LANG_EN = "en_US"
DEFAULT_LANGUAGE = LANG_EN
SUPPORTED_LANGUAGES = (LANG_ZH, LANG_EN)
SETTINGS_ORGANIZATION = "PINE"
SETTINGS_APPLICATION = "PINE"
SETTINGS_LANGUAGE_KEY = "ui/language"

_language = DEFAULT_LANGUAGE


# Canonical interface strings remain Chinese in the existing application code.
# This catalog changes display text only; user data, paths, enum values, model
# names and serialized field names are deliberately left untouched.
_CATALOG_PATH = Path(__file__).resolve().parent / "locales" / "en.json"


def _load_english_catalog() -> tuple[dict[str, str], dict[str, str]]:
    try:
        payload = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to load translation catalog: {_CATALOG_PATH}") from exc

    if payload.get("schema_version") != 1 or payload.get("language") != LANG_EN:
        raise RuntimeError(f"Unsupported translation catalog: {_CATALOG_PATH}")
    exact = payload.get("exact")
    fragments = payload.get("fragments")
    if not isinstance(exact, dict) or not isinstance(fragments, dict):
        raise RuntimeError(f"Invalid translation catalog structure: {_CATALOG_PATH}")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in exact.items()):
        raise RuntimeError(f"Invalid exact translations in: {_CATALOG_PATH}")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in fragments.items()):
        raise RuntimeError(f"Invalid fragment translations in: {_CATALOG_PATH}")
    return exact, fragments


_EXACT_EN, _FRAGMENT_EN = _load_english_catalog()


# Pairs used only when runtime values have already been interpolated into a
# Chinese message. Longer fragments are applied first to preserve grammar.


_PUNCTUATION = (
    ("：", ": "),
    ("，", ", "),
    ("；", "; "),
    ("。", "."),
    ("（", " ("),
    ("）", ")"),
    ("“", '"'),
    ("”", '"'),
)
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_SORTED_FRAGMENTS = tuple(sorted(_FRAGMENT_EN.items(), key=lambda item: len(item[0]), reverse=True))


def current_language() -> str:
    return _language


def is_english() -> bool:
    return _language == LANG_EN


def current_locale() -> QLocale:
    if is_english():
        return QLocale(QLocale.English, QLocale.UnitedStates)
    return QLocale(QLocale.Chinese, QLocale.China)


def initialize_language() -> str:
    settings = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)
    value = str(settings.value(SETTINGS_LANGUAGE_KEY, DEFAULT_LANGUAGE))
    return set_language(value, persist=False)


def set_language(language: str, *, persist: bool = True) -> str:
    global _language
    normalized = language if language in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE
    _language = normalized
    QLocale.setDefault(current_locale())
    if persist:
        settings = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)
        settings.setValue(SETTINGS_LANGUAGE_KEY, normalized)
        settings.sync()
    return _language


def translate_for(language: str, text: object) -> str:
    source = "" if text is None else str(text)
    if language != LANG_EN or not source:
        return source
    exact = _EXACT_EN.get(source)
    if exact is not None:
        return exact

    rendered = source
    changed = False
    for zh_text, en_text in _SORTED_FRAGMENTS:
        if zh_text in rendered:
            rendered = rendered.replace(zh_text, en_text)
            changed = True
    if changed:
        for zh_mark, en_mark in _PUNCTUATION:
            rendered = rendered.replace(zh_mark, en_mark)
        rendered = re.sub(r"[ ]{2,}", " ", rendered)
        rendered = rendered.replace(" \n", "\n").strip() if source.strip() == source else rendered
    return rendered


def tr(text: object) -> str:
    return translate_for(_language, text)


def has_cjk(text: object) -> bool:
    return bool(_CJK_RE.search("" if text is None else str(text)))


class Label(_QLabel):
    """QLabel that keeps canonical text and renders it in the active language."""

    def __init__(self, text: object = "", parent: Optional[QWidget] = None, flags=Qt.WindowFlags()) -> None:
        if isinstance(text, QWidget):
            parent = text
            text = ""
        super().__init__(parent, flags)
        self._i18n_source_text = ""
        self.setText(text)

    def setText(self, text: object) -> None:  # type: ignore[override]
        self._i18n_source_text = "" if text is None else str(text)
        super().setText(tr(self._i18n_source_text))

    def retranslate_i18n(self) -> None:
        super().setText(tr(self._i18n_source_text))


class Dialog(_QDialog):
    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        retranslate_widget_tree(self)
        super().showEvent(event)


def bind_translatable_line_edit(edit: QLineEdit, source_text: str) -> QLineEdit:
    edit._i18n_text_source = str(source_text)  # type: ignore[attr-defined]
    edit._i18n_text_last = edit.text()  # type: ignore[attr-defined]
    edit._i18n_text_edited = False  # type: ignore[attr-defined]

    def mark_edited(_text: str) -> None:
        edit._i18n_text_edited = True  # type: ignore[attr-defined]

    edit.textEdited.connect(mark_edited)
    return edit


def _apply_string_property(obj, key: str, getter: Callable[[], str], setter: Callable[[str], None]) -> None:
    source_attr = f"_i18n_source_{key}"
    last_attr = f"_i18n_last_{key}"
    current = str(getter() or "")
    if not hasattr(obj, source_attr):
        setattr(obj, source_attr, current)
    else:
        last = str(getattr(obj, last_attr, ""))
        if current != last and current != tr(getattr(obj, source_attr)):
            setattr(obj, source_attr, current)
    rendered = tr(getattr(obj, source_attr))
    if current != rendered:
        setter(rendered)
    setattr(obj, last_attr, rendered)


def _retranslate_combo(combo: QComboBox) -> None:
    sources = getattr(combo, "_i18n_item_sources", None)
    lasts = getattr(combo, "_i18n_item_lasts", None)
    if not isinstance(sources, list) or len(sources) != combo.count():
        sources = [combo.itemText(index) for index in range(combo.count())]
        lasts = list(sources)
    else:
        for index in range(combo.count()):
            current = combo.itemText(index)
            if current != lasts[index] and current != tr(sources[index]):
                sources[index] = current
    blocked = combo.blockSignals(True)
    try:
        new_lasts = []
        for index, source in enumerate(sources):
            rendered = _EXACT_EN.get(source, source) if is_english() else source
            combo.setItemText(index, rendered)
            new_lasts.append(rendered)
    finally:
        combo.blockSignals(blocked)
    combo._i18n_item_sources = sources  # type: ignore[attr-defined]
    combo._i18n_item_lasts = new_lasts  # type: ignore[attr-defined]


def retranslate_widget_tree(root: QWidget) -> None:
    widgets = [root, *root.findChildren(QWidget)]
    locale = current_locale()
    for widget in widgets:
        widget.setLocale(locale)
        if hasattr(widget, "retranslate_i18n"):
            widget.retranslate_i18n()  # type: ignore[attr-defined]
        elif isinstance(widget, _QLabel):
            _apply_string_property(widget, "text", widget.text, widget.setText)

        if isinstance(widget, QAbstractButton):
            _apply_string_property(widget, "text", widget.text, widget.setText)
        if isinstance(widget, QGroupBox):
            _apply_string_property(widget, "title", widget.title, widget.setTitle)
        if isinstance(widget, QLineEdit):
            _apply_string_property(widget, "placeholder", widget.placeholderText, widget.setPlaceholderText)
            if hasattr(widget, "_i18n_text_source") and not getattr(widget, "_i18n_text_edited", False):
                source = str(widget._i18n_text_source)  # type: ignore[attr-defined]
                rendered = tr(source)
                if widget.text() != rendered:
                    widget.setText(rendered)
                widget._i18n_text_last = rendered  # type: ignore[attr-defined]
        if isinstance(widget, QComboBox):
            _retranslate_combo(widget)
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            _apply_string_property(widget, "prefix", widget.prefix, widget.setPrefix)
            _apply_string_property(widget, "suffix", widget.suffix, widget.setSuffix)
        if isinstance(widget, QTabWidget):
            sources = getattr(widget, "_i18n_tab_sources", None)
            if not isinstance(sources, list) or len(sources) != widget.count():
                sources = [widget.tabText(index) for index in range(widget.count())]
            for index, source in enumerate(sources):
                widget.setTabText(index, tr(source))
            widget._i18n_tab_sources = sources  # type: ignore[attr-defined]

        _apply_string_property(widget, "tooltip", widget.toolTip, widget.setToolTip)
        _apply_string_property(widget, "status_tip", widget.statusTip, widget.setStatusTip)
        _apply_string_property(widget, "whats_this", widget.whatsThis, widget.setWhatsThis)
        if widget.isWindow():
            _apply_string_property(widget, "window_title", widget.windowTitle, widget.setWindowTitle)
        widget.update()

    for action in root.findChildren(QAction):
        _apply_string_property(action, "text", action.text, action.setText)
        _apply_string_property(action, "tooltip", action.toolTip, action.setToolTip)


def retranslate_all_windows() -> None:
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        if isinstance(widget, QWidget):
            retranslate_widget_tree(widget)


class MessageBox(_QMessageBox):
    _BUTTON_LABELS = (
        (_QMessageBox.Ok, "确定"),
        (_QMessageBox.Cancel, "取消"),
        (_QMessageBox.Yes, "是"),
        (_QMessageBox.No, "否"),
        (_QMessageBox.Close, "关闭"),
        (_QMessageBox.Save, "保存"),
        (_QMessageBox.Open, "打开"),
    )

    @classmethod
    def _show(cls, icon, parent, title, text=None, buttons=None, default_button=None):
        if text is None:
            text = title
            title = "错误"
        box = _QMessageBox(parent)
        box.setIcon(icon)
        box.setWindowTitle(tr(title))
        box.setText(tr(text))
        box.setTextFormat(Qt.AutoText)
        box.setStandardButtons(buttons if buttons is not None else _QMessageBox.Ok)
        if default_button not in (None, _QMessageBox.NoButton):
            box.setDefaultButton(default_button)
        for standard_button, source_label in cls._BUTTON_LABELS:
            button = box.button(standard_button)
            if button is not None:
                button.setText(tr(source_label))
        return box.exec_()

    @classmethod
    def information(cls, parent, title, text=None, buttons=_QMessageBox.Ok, defaultButton=_QMessageBox.NoButton):
        return cls._show(_QMessageBox.Information, parent, title, text, buttons, defaultButton)

    @classmethod
    def warning(cls, parent, title, text=None, buttons=_QMessageBox.Ok, defaultButton=_QMessageBox.NoButton):
        return cls._show(_QMessageBox.Warning, parent, title, text, buttons, defaultButton)

    @classmethod
    def critical(cls, parent, title, text=None, buttons=_QMessageBox.Ok, defaultButton=_QMessageBox.NoButton):
        return cls._show(_QMessageBox.Critical, parent, title, text, buttons, defaultButton)

    @classmethod
    def question(cls, parent, title, text, buttons=_QMessageBox.Yes | _QMessageBox.No, defaultButton=_QMessageBox.NoButton):
        return cls._show(_QMessageBox.Question, parent, title, text, buttons, defaultButton)


class FileDialog(_QFileDialog):
    @staticmethod
    def getExistingDirectory(parent=None, caption="", directory="", options=_QFileDialog.ShowDirsOnly):
        return _QFileDialog.getExistingDirectory(parent, tr(caption), directory, options)

    @staticmethod
    def getOpenFileName(parent=None, caption="", directory="", filter="", initialFilter="", options=_QFileDialog.Options()):
        return _QFileDialog.getOpenFileName(parent, tr(caption), directory, tr(filter), tr(initialFilter), options)

    @staticmethod
    def getSaveFileName(parent=None, caption="", directory="", filter="", initialFilter="", options=_QFileDialog.Options()):
        return _QFileDialog.getSaveFileName(parent, tr(caption), directory, tr(filter), tr(initialFilter), options)


class InputDialog(_QInputDialog):
    @staticmethod
    def getText(parent, title, label, echo=QLineEdit.Normal, text="", flags=Qt.WindowFlags(), inputMethodHints=Qt.ImhNone):
        dialog = _QInputDialog(parent, flags)
        dialog.setInputMode(_QInputDialog.TextInput)
        dialog.setWindowTitle(tr(title))
        dialog.setLabelText(tr(label))
        dialog.setTextEchoMode(echo)
        dialog.setTextValue(text)
        dialog.setInputMethodHints(inputMethodHints)
        dialog.setOkButtonText(tr("确定"))
        dialog.setCancelButtonText(tr("取消"))
        accepted = dialog.exec_() == _QDialog.Accepted
        return dialog.textValue(), accepted
