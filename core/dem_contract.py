"""Identify the exact normalized elevation channel consumed by final.onnx."""
import hashlib
import numpy as np


METHOD = "myfill_then_whitebox_v1"
REBUILD = "请先为该流域重新生成双填洼静态数据，再重新预测。"


def dem_metadata(static):
    channel = np.ascontiguousarray(static[0], dtype="<f4")
    return {"method": METHOD, "sha256_fp32": hashlib.sha256(channel).hexdigest()}


def matches_dem(static, metadata):
    marker = metadata.get("model_dem")
    return isinstance(marker, dict) and marker.get("method") == METHOD and marker == dem_metadata(static)
