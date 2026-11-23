from pathlib import Path

from app_runtime.paths import MODELS_DIR


def list_model_names() -> list[str]:
    return ["final.onnx"] if (MODELS_DIR / "final.onnx").is_file() else []


def resolve_model_file(model_name: str) -> Path:
    name = str(model_name).strip()
    if name != "final.onnx":
        raise ValueError("PINE uses only models/final.onnx")
    return MODELS_DIR / name
