"""Publish related run files from a staging directory on the same volume."""
from pathlib import Path


def publish(stage: Path, dest: Path, names) -> None:
    saved, installed = [], []
    try:
        for name in names:
            if (dest / name).exists():
                (dest / name).replace(stage / (name + ".bak"))
                saved.append(name)
            (stage / name).replace(dest / name)
            installed.append(name)
    except OSError:
        for name in reversed(installed):
            (dest / name).unlink()
        for name in saved:
            (stage / (name + ".bak")).replace(dest / name)
        raise
