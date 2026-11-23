"""Small, Qt-free translation table for labels drawn inside exported images."""

from __future__ import annotations


LANG_EN = "en_US"

_ENGLISH = {
    "降雨 / 累计降雨量（mm）": "Rainfall / Cumulative rainfall (mm)",
    "淹没深度（m）": "Inundation Depth (m)",
    "调查最大水深": "Surveyed Max Depth",
    "时间": "Time",
    "降雨": "Rainfall",
    "降雨（mm）": "Rainfall (mm)",
    "洪调洪峰流量": "Routed Peak Discharge",
    "流量（m3/s）": "Discharge (m³/s)",
    "xx灾害": "Unnamed Flood Event",
    "输入雨量": "Input Rainfall",
    "累计降雨量": "Cumulative rainfall",
    "面平均雨量 - 断面流量过程": "Areal-Mean Rainfall – Cross-Section Discharge Hydrograph",
    "淹没水深 - 参考结果": "Inundation Depth – Reference Result",
    "淹没水深 - 水文水动力代理模型": "Inundation Depth – Hydrologic–Hydrodynamic Surrogate Model",
    "断面流量过程": "Discharge Hydrograph",
    "参考结果": "Reference Result",
    "水文水动力代理模型": "Hydrologic–Hydrodynamic Surrogate Model",
}


def translate_image_text(language: str, text: object) -> str:
    source = "" if text is None else str(text)
    if str(language) not in {LANG_EN, "en"}:
        return source
    return _ENGLISH.get(source, source)


__all__ = ["LANG_EN", "translate_image_text"]
