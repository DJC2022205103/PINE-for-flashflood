"""Public, Qt-free functions for preparing and exporting comparison images."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from PIL import Image

from core.image_export.options import (
    DEFAULT_AI_MODEL_NAME,
    DEFAULT_PHYSICAL_MODEL_NAME,
    GIF_FRAME_SECONDS_DEFAULT,
    PlotOptions,
)
from core.image_export.preparation import (
    ResultLoader,
    prepare_comparison_plot_data,
    resolve_preview_frame_index,
    resolve_single_frame_index,
)
from core.image_export.renderer import MatplotlibImageRenderer
from core.image_export.translations import translate_image_text


DEFAULT_TITLES = (
    "输入雨量",
    "累计降雨量",
    "面平均雨量 - 断面流量过程",
    "淹没水深 - 参考结果",
    "淹没水深 - 水文水动力代理模型",
    "断面流量过程",
)
DEFAULT_LEGEND_LOCS = (
    "upper right",
    "upper right",
    "upper right",
    "upper right",
    "upper right",
    "upper left",
)


def build_plot_options(
    physical_result: Path | str,
    model_result: Path | str,
    section_path: Path | str,
    *,
    event_name: Optional[str] = None,
    start_time: Optional[datetime] = None,
    titles: Optional[Sequence[str]] = None,
    legend_locs: Optional[Sequence[str]] = None,
    flood_peak_flow: Optional[float] = None,
    surveyed_max_depth: Optional[float] = None,
    single_frame_mode: str = "manual",
    single_frame_time: Optional[datetime] = None,
    physical_model_name: Optional[str] = None,
    ai_model_name: Optional[str] = None,
    language: str = "zh_CN",
) -> PlotOptions:
    """Build complete render options from only result and section paths.

    Missing presentation values receive the same defaults as the desktop
    dialog. When ``start_time`` is omitted, a deterministic 1970-01-01 hourly
    axis is used rather than reading the host clock.
    """

    origin = start_time or datetime(1970, 1, 1)
    if not isinstance(origin, datetime):
        raise TypeError("start_time must be a datetime or None")
    mode = str(single_frame_mode)
    if mode not in {"manual", "max_rain", "max_depth"}:
        raise ValueError(f"Unsupported single-frame mode: {mode!r}")

    resolved_titles = (
        [translate_image_text(language, title) for title in DEFAULT_TITLES]
        if titles is None
        else [str(title) for title in titles]
    )
    resolved_legends = (
        list(DEFAULT_LEGEND_LOCS)
        if legend_locs is None
        else [str(location) for location in legend_locs]
    )
    if len(resolved_titles) != 6:
        raise ValueError("titles must contain exactly 6 values")
    if len(resolved_legends) != 6:
        raise ValueError("legend_locs must contain exactly 6 values")

    return PlotOptions(
        section_path=Path(section_path),
        event_name=(
            str(event_name)
            if event_name is not None and str(event_name).strip()
            else translate_image_text(language, "xx灾害")
        ),
        start_time=origin,
        physical_result=Path(physical_result),
        model_result=Path(model_result),
        titles=resolved_titles,
        legend_locs=resolved_legends,
        flood_peak_flow=None if flood_peak_flow is None else float(flood_peak_flow),
        surveyed_max_depth=(
            None if surveyed_max_depth is None else float(surveyed_max_depth)
        ),
        single_frame_mode=mode,
        single_frame_time=single_frame_time or origin,
        physical_model_name=(
            str(physical_model_name)
            if physical_model_name is not None and str(physical_model_name).strip()
            else translate_image_text(language, DEFAULT_PHYSICAL_MODEL_NAME)
        ),
        ai_model_name=(
            str(ai_model_name)
            if ai_model_name is not None and str(ai_model_name).strip()
            else translate_image_text(language, DEFAULT_AI_MODEL_NAME)
        ),
        language=str(language),
    )


def render_prepared_comparison_frame(
    data: dict[str, Any],
    options: PlotOptions,
    frame_index: int,
    *,
    dpi: int = 300,
    renderer: Optional[MatplotlibImageRenderer] = None,
) -> Image.Image:
    """Render one zero-based frame from already prepared data."""

    active_renderer = renderer or MatplotlibImageRenderer()
    return active_renderer.render_frame(data, options, int(frame_index), dpi=int(dpi))


def resolve_comparison_preview_frame(
    physical_result: Path | str,
    model_result: Path | str,
    section_path: Path | str,
    start_time: Optional[datetime] = None,
    *,
    strict_inputs: bool = False,
    result_loader: Optional[ResultLoader] = None,
) -> int:
    """Return the zero-based frame selected by the desktop preview rule.

    The selected frame is the time step containing the largest physical-model
    water depth anywhere in the result grid.
    """

    data = prepare_comparison_plot_data(
        physical_result,
        model_result,
        section_path,
        start_time,
        strict_inputs=strict_inputs,
        result_loader=result_loader,
    )
    return resolve_preview_frame_index(data)


def render_comparison_frame(
    physical_result: Path | str,
    model_result: Path | str,
    section_path: Path | str,
    *,
    frame_index: int = 0,
    dpi: int = 300,
    strict_inputs: bool = False,
    result_loader: Optional[ResultLoader] = None,
    **plot_options: Any,
) -> Image.Image:
    """Prepare and render one frame directly from two results and a section."""

    options = build_plot_options(
        physical_result,
        model_result,
        section_path,
        **plot_options,
    )
    data = prepare_comparison_plot_data(
        physical_result,
        model_result,
        section_path,
        options.start_time,
        strict_inputs=strict_inputs,
        result_loader=result_loader,
    )
    return render_prepared_comparison_frame(data, options, frame_index, dpi=dpi)


def export_prepared_comparison_image(
    data: dict[str, Any],
    options: PlotOptions,
    output_path: Path | str,
    *,
    frame_index: Optional[int] = None,
    dpi: int = 600,
    renderer: Optional[MatplotlibImageRenderer] = None,
) -> dict[str, Any]:
    """Write one PNG from prepared data and return structured metadata."""

    selected = (
        resolve_single_frame_index(data, options)
        if frame_index is None
        else int(frame_index)
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image = render_prepared_comparison_frame(
        data,
        options,
        selected,
        dpi=dpi,
        renderer=renderer,
    )
    try:
        image.save(target, format="PNG", dpi=(int(dpi), int(dpi)))
        width, height = image.size
    finally:
        image.close()
    return {
        "output_path": str(target),
        "frame_index": selected,
        "step_number": selected + 1,
        "timestamp": data["time_axis"][selected].isoformat(),
        "dpi": int(dpi),
        "width": int(width),
        "height": int(height),
    }


def export_comparison_image(
    physical_result: Path | str,
    model_result: Path | str,
    section_path: Path | str,
    output_path: Path | str,
    *,
    frame_index: Optional[int] = None,
    dpi: int = 600,
    strict_inputs: bool = False,
    result_loader: Optional[ResultLoader] = None,
    **plot_options: Any,
) -> dict[str, Any]:
    """Prepare and write one PNG directly from result and section paths."""

    options = build_plot_options(
        physical_result,
        model_result,
        section_path,
        **plot_options,
    )
    data = prepare_comparison_plot_data(
        physical_result,
        model_result,
        section_path,
        options.start_time,
        strict_inputs=strict_inputs,
        result_loader=result_loader,
    )
    return export_prepared_comparison_image(
        data,
        options,
        output_path,
        frame_index=frame_index,
        dpi=dpi,
    )


def export_prepared_comparison_gif(
    data: dict[str, Any],
    options: PlotOptions,
    output_path: Path | str,
    *,
    frame_interval_seconds: float = GIF_FRAME_SECONDS_DEFAULT,
    dpi: int = 300,
    loop: int = 0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    renderer: Optional[MatplotlibImageRenderer] = None,
) -> dict[str, Any]:
    """Write all prepared frames as a palette GIF."""

    interval = float(frame_interval_seconds)
    if not 0.1 <= interval <= 60.0:
        raise ValueError("frame_interval_seconds must be between 0.1 and 60.0")
    if int(loop) < 0:
        raise ValueError("loop must be non-negative")
    total_steps = int(data["steps"])
    if total_steps < 1:
        raise ValueError("prepared comparison data contains no frames")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(100, int(round(interval * 1000)))
    with tempfile.TemporaryDirectory(prefix="flashflood_gif_") as temporary_dir:
        frame_paths: list[Path] = []
        width = height = 0
        for frame_index in range(total_steps):
            image = render_prepared_comparison_frame(
                data,
                options,
                frame_index,
                dpi=dpi,
                renderer=renderer,
            )
            try:
                if frame_index == 0:
                    width, height = image.size
                frame_path = Path(temporary_dir) / f"frame_{frame_index:06d}.png"
                image.save(frame_path, format="PNG")
                frame_paths.append(frame_path)
            finally:
                image.close()
            if progress_callback is not None:
                progress_callback(frame_index + 1, total_steps)

        with Image.open(frame_paths[0]) as first_source:
            first_rgb = first_source.convert("RGB")
        try:
            first_palette = first_rgb.convert("P", palette=Image.ADAPTIVE, colors=256)
        finally:
            first_rgb.close()

        def remaining_palette_frames():
            for frame_path in frame_paths[1:]:
                with Image.open(frame_path) as source:
                    rgb = source.convert("RGB")
                try:
                    palette_frame = rgb.quantize(
                        palette=first_palette,
                        dither=Image.Dither.NONE,
                    )
                finally:
                    rgb.close()
                try:
                    yield palette_frame
                finally:
                    palette_frame.close()

        try:
            first_palette.save(
                target,
                format="GIF",
                save_all=True,
                append_images=remaining_palette_frames(),
                duration=duration_ms,
                loop=int(loop),
                optimize=False,
                disposal=2,
            )
        finally:
            first_palette.close()
    return {
        "output_path": str(target),
        "frames": total_steps,
        "frame_interval_seconds": interval,
        "duration_ms": duration_ms,
        "loop": int(loop),
        "dpi": int(dpi),
        "width": int(width),
        "height": int(height),
    }


def export_comparison_gif(
    physical_result: Path | str,
    model_result: Path | str,
    section_path: Path | str,
    output_path: Path | str,
    *,
    frame_interval_seconds: float = GIF_FRAME_SECONDS_DEFAULT,
    dpi: int = 300,
    loop: int = 0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    strict_inputs: bool = False,
    result_loader: Optional[ResultLoader] = None,
    **plot_options: Any,
) -> dict[str, Any]:
    """Prepare and write a GIF directly from result and section paths."""

    options = build_plot_options(
        physical_result,
        model_result,
        section_path,
        **plot_options,
    )
    data = prepare_comparison_plot_data(
        physical_result,
        model_result,
        section_path,
        options.start_time,
        strict_inputs=strict_inputs,
        result_loader=result_loader,
    )
    return export_prepared_comparison_gif(
        data,
        options,
        output_path,
        frame_interval_seconds=frame_interval_seconds,
        dpi=dpi,
        loop=loop,
        progress_callback=progress_callback,
    )


__all__ = [
    "DEFAULT_LEGEND_LOCS",
    "DEFAULT_TITLES",
    "build_plot_options",
    "export_comparison_gif",
    "export_comparison_image",
    "export_prepared_comparison_gif",
    "export_prepared_comparison_image",
    "prepare_comparison_plot_data",
    "render_comparison_frame",
    "render_prepared_comparison_frame",
    "resolve_comparison_preview_frame",
]
