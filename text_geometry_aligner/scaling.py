"""Scale input geometry from image pixels to ALTO coordinates."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from .models import AlignmentPage, BoundingBox, OutputGeometry, Polygon

logger = logging.getLogger(__name__)

# Scale factors whose ratio differs from 1 by more than this mean the image
# and the ALTO page differ in shape, as a crop would, not only in resolution.
ASPECT_RATIO_TOLERANCE = 0.01


def read_image_size(path: str | os.PathLike[str]) -> tuple[int, int]:
    """Return the width and height of an image, reading only its header."""

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to read image sizes. Install it with: "
            "python -m pip install Pillow"
        ) from exc

    source_path = Path(path)
    try:
        with Image.open(source_path) as image:
            return image.size
    except OSError as exc:
        raise ValueError(
            f"Pillow could not read image: {source_path}"
        ) from exc


def set_image_size(
    page: AlignmentPage,
    width: float,
    height: float,
) -> None:
    """Record the size of the image the page's input geometry was measured on."""

    for name, value in (("width", width), ("height", height)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"image {name} must be positive: {value!r}")
    if page.input_geometry_scale is not None:
        raise ValueError(
            f"Input geometry of page {page.page_key} is already scaled"
        )
    page.image_width = width
    page.image_height = height


def scale_geometry(
    geometry: OutputGeometry,
    scale_x: float,
    scale_y: float,
) -> OutputGeometry:
    """Return the geometry with x multiplied by scale_x and y by scale_y."""

    if isinstance(geometry, BoundingBox):
        return BoundingBox(
            x=geometry.x * scale_x,
            y=geometry.y * scale_y,
            width=geometry.width * scale_x,
            height=geometry.height * scale_y,
        )
    return Polygon(
        points=tuple((x * scale_x, y * scale_y) for x, y in geometry.points)
    )


def scale_input_geometry_to_alto(page: AlignmentPage) -> None:
    """Scale the page's input geometry from image pixels to ALTO coordinates.

    The geometry is taken as measured on an image of ``page.image_width`` x
    ``page.image_height`` pixels and scaled by ALTO page size / image size,
    each axis on its own. The factors are kept in
    ``page.input_geometry_scale``; a page that has them is not scaled again.

    Nothing is scaled when the image size is unknown, and with a warning when
    the ALTO page has no size. Equal sizes give the factors ``(1.0, 1.0)``.
    """

    if page.input_geometry_scale is not None:
        return
    if page.image_width is None or page.image_height is None:
        return
    if not (_positive(page.alto_width) and _positive(page.alto_height)):
        logger.warning(
            "ALTO page size is missing for %s; input geometry measured on a "
            "%gx%g image is used unscaled",
            page.alto_file_path or page.page_key,
            page.image_width,
            page.image_height,
        )
        return

    scale_x = page.alto_width / page.image_width
    scale_y = page.alto_height / page.image_height
    page.input_geometry_scale = (scale_x, scale_y)
    if scale_x == 1.0 and scale_y == 1.0:
        return

    message = (
        "Scaling input geometry of page %s from the %gx%g image to the "
        "%gx%g ALTO page (x by %.4f, y by %.4f)"
    )
    arguments = (
        page.page_key,
        page.image_width,
        page.image_height,
        page.alto_width,
        page.alto_height,
        scale_x,
        scale_y,
    )
    if abs(scale_x / scale_y - 1.0) > ASPECT_RATIO_TOLERANCE:
        logger.warning(
            message + "; their aspect ratios differ, so the image may be "
            "cropped rather than only resized",
            *arguments,
        )
    else:
        logger.info(message, *arguments)

    for region in page.regions:
        if region.input_geometry is not None:
            region.input_geometry = scale_geometry(
                region.input_geometry,
                scale_x,
                scale_y,
            )


def _positive(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0
