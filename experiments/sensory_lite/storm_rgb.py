"""File-backed RGB capture from the already-active PXR/Storm viewport."""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from omni.kit.viewport.utility import capture_viewport_to_file, next_viewport_frame_async

from .png_lite import _CHANNELS, inspect_png
from .sensory_frame import SensoryFrame


async def capture_storm_rgb(
    viewport,
    output_path,
    *,
    timestamp_s: float,
    frame: str | None = None,
    renderer_plugin: str | None = None,
    frame_wait_count: int = 4,
    completion_frames: int = 30,
    timeout_s: float = 40.0,
) -> SensoryFrame:
    """Capture the existing viewport without creating a render product or RTX annotator."""
    if viewport is None:
        raise RuntimeError("Storm RGB capture requires an active viewport")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)

    camera_path = str(getattr(viewport, "camera_path", "") or "")
    frame_name = str(frame or camera_path).strip()
    if not frame_name:
        raise RuntimeError("Storm RGB capture requires an active camera path or explicit frame")

    try:
        resolution = tuple(int(v) for v in viewport.resolution)
    except Exception:
        resolution = None
    render_product_path = str(getattr(viewport, "render_product_path", "") or "")
    hydra_engine = str(getattr(viewport, "hydra_engine", "") or "")
    render_mode = str(getattr(viewport, "render_mode", "") or "")

    await asyncio.wait_for(
        next_viewport_frame_async(viewport, n_frames=max(1, int(frame_wait_count))),
        timeout=timeout_s,
    )
    capture = capture_viewport_to_file(viewport, file_path=str(target), is_hdr=False)
    await asyncio.wait_for(
        capture.wait_for_result(completion_frames=max(1, int(completion_frames))),
        timeout=timeout_s,
    )

    if not target.is_file():
        raise RuntimeError(f"Storm viewport capture did not create {target}")
    png = inspect_png(target)
    if resolution and (png["width"], png["height"]) != resolution:
        raise RuntimeError(
            "Storm viewport capture dimensions do not match viewport resolution: "
            f"capture={(png['width'], png['height'])} viewport={resolution}"
        )

    metadata = {
        "provider": "pxr-storm-viewport",
        "camera_path": camera_path,
        "width": png["width"],
        "height": png["height"],
        "channels": _CHANNELS[png["color_type"]],
        "dtype": "uint8",
        "format": "png",
        "artifact_bytes": png["bytes"],
        "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "capture_route": "omni.kit.viewport.utility.capture_viewport_to_file",
        "native_rtx_annotator": False,
        "render_product_path": render_product_path,
        "hydra_engine": hydra_engine,
        "render_mode": render_mode,
        "non_uniform": bool(png["non_uniform"]),
    }
    if renderer_plugin:
        metadata["renderer_plugin"] = str(renderer_plugin)

    return SensoryFrame(
        modality="rgb",
        timestamp_s=timestamp_s,
        frame=frame_name,
        data=str(target),
        source="pxr-storm-viewport",
        metadata=metadata,
    )
