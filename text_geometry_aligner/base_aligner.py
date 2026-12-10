from __future__ import annotations

import argparse
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from .io_alto import ALTOPage, ALTOReader
from .geometry_building import (
    GeometryBuilder,
    OrthogonalPolygonGeometryBuilder,
    UnionBoundingBoxGeometryBuilder,
)
from .models import (
    AlignmentDocument,
    AlignmentMode,
    AlignmentPage,
    InputFormat,
    OutputGeometryFormat,
    OutputGeometrySource,
    OutputTextSource,
)
from .rendering import AlignmentRenderer, PillowAlignmentRenderer
from .scaling import (
    read_image_size,
    scale_input_geometry_to_alto,
    set_image_size,
)
from .text_building import SpaceSeparatedTextBuilder, TextBuilder

logger = logging.getLogger(__name__)

ALTO_TEXT_FORMAT_CHOICES = ("space-separated",)
JSON_OUTPUT_FORMAT_CHOICES = ("package", "label-studio")

IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


class AlignmentPageWriter(Protocol):
    """Writer contract used by alignment workflows."""

    def to_data(self, page: AlignmentPage) -> dict[str, Any]: ...

    def write(
        self,
        page: AlignmentPage,
        output_path: str | os.PathLike[str],
    ) -> None: ...


def _build_text_builder(output_format: str) -> TextBuilder:
    if output_format == "space-separated":
        return SpaceSeparatedTextBuilder()
    raise ValueError(
        f"Unsupported output ALTO text format: {output_format}"
    )


def _build_renderer(args: argparse.Namespace) -> AlignmentRenderer:
    return PillowAlignmentRenderer(
        font_size=args.render_font_size,
        show_field_names=args.render_field_names,
    )


def _build_geometry_builder(
    output_format: OutputGeometryFormat,
) -> GeometryBuilder:
    if output_format is OutputGeometryFormat.BBOX:
        return UnionBoundingBoxGeometryBuilder()
    if output_format is OutputGeometryFormat.POLYGON:
        return OrthogonalPolygonGeometryBuilder()
    raise ValueError(
        f"Unsupported output ALTO geometry format: {output_format}"
    )


class BaseAligner(ABC):
    """Shared document, page pairing, output, and rendering workflow."""

    alignment_mode: AlignmentMode
    supported_input_formats: tuple[InputFormat, ...]

    def __init__(
        self,
        *,
        json_writer: AlignmentPageWriter,
        alto_reader: ALTOReader | None = None,
        output_geometry_format: OutputGeometryFormat | str = (
            OutputGeometryFormat.BBOX
        ),
        geometry_builder: GeometryBuilder | None = None,
        text_builder: TextBuilder | None = None,
        renderer: AlignmentRenderer | None = None,
    ):
        self.alto_reader = alto_reader or ALTOReader()
        self.json_writer = json_writer
        self.output_geometry_format = OutputGeometryFormat(
            output_geometry_format
        )
        self.geometry_builder = geometry_builder or _build_geometry_builder(
            self.output_geometry_format
        )
        self.text_builder = text_builder or _build_text_builder(
            ALTO_TEXT_FORMAT_CHOICES[0]
        )
        self.renderer = renderer or PillowAlignmentRenderer()

    @abstractmethod
    def read_input_page(
        self,
        input_file: Path,
        input_format: InputFormat,
        page_key: str,
    ) -> AlignmentPage:
        raise NotImplementedError

    @abstractmethod
    def align_page(
        self,
        alto_page: ALTOPage,
        page: AlignmentPage,
    ) -> AlignmentPage:
        raise NotImplementedError

    @property
    def render_text_source(self) -> OutputTextSource:
        return OutputTextSource.JSON

    @property
    def render_geometry_source(self) -> OutputGeometrySource:
        return OutputGeometrySource.ALTO

    @property
    def render_geometry_format(self) -> OutputGeometryFormat:
        return self.output_geometry_format

    def process_file(
        self,
        alto_file: str | os.PathLike[str],
        input_file: str | os.PathLike[str],
        json_output_file: str | os.PathLike[str] | None = None,
        *,
        input_format: InputFormat | str = InputFormat.JSON,
        image_file: str | os.PathLike[str] | None = None,
        image_size: tuple[float, float] | None = None,
        render_output_file: str | os.PathLike[str] | None = None,
    ) -> AlignmentDocument:
        """Align one input/ALTO pair and optionally export its JSON.

        ``image_size`` is the width and height of the image the input
        geometry was measured on, and ``image_file`` that image: the geometry
        is scaled from its pixels to ALTO coordinates when the sizes differ.
        A given ``image_size`` is used as it is; otherwise the size is read
        from ``image_file``. ``image_file`` is also the image rendered when
        ``render_output_file`` is given.
        """

        if render_output_file is not None and image_file is None:
            raise ValueError("render_output_file requires image_file")

        parsed_format = self._validate_input_format(input_format)
        input_path = Path(input_file)
        alto_path = Path(alto_file)
        page = self.read_input_page(
            input_path,
            parsed_format,
            _page_key(input_path),
        )
        if image_size is not None:
            set_image_size(page, *image_size)
        elif image_file is not None:
            _set_image_size(page, Path(image_file))
        parsed_alto = self.alto_reader.read(alto_path)
        self._attach_alto(page, parsed_alto, alto_path)
        self.align_page(parsed_alto, page)
        if json_output_file is not None:
            self.json_writer.write(
                page,
                Path(json_output_file),
            )

        if image_file is not None and render_output_file is not None:
            self.renderer.render(
                image_path=image_file,
                output_path=render_output_file,
                page=page,
                output_text_source=self.render_text_source,
                output_geometry_source=self.render_geometry_source,
                output_geometry_format=self.render_geometry_format,
            )

        return AlignmentDocument(
            alignment_mode=self.alignment_mode,
            pages=[page],
            input_path=input_path.parent,
            alto_path=alto_path.parent,
        )

    def process_directories(
        self,
        alto_input_dir: str | os.PathLike[str],
        input_dir: str | os.PathLike[str],
        json_output_dir: str | os.PathLike[str] | None = None,
        *,
        input_format: InputFormat | str = InputFormat.JSON,
        images_input_dir: str | os.PathLike[str] | None = None,
        render_output_dir: str | os.PathLike[str] | None = None,
        fail_on_missing_alto: bool = False,
    ) -> AlignmentDocument:
        """Discover top-level files and delegate to :meth:`process_files`."""
        if render_output_dir is not None and images_input_dir is None:
            raise ValueError("render_output_dir requires images_input_dir")

        parsed_format = self._validate_input_format(input_format)
        alto_dir = Path(alto_input_dir)
        source_dir = Path(input_dir)
        images_dir = (
            None if images_input_dir is None else Path(images_input_dir)
        )
        _require_directory(alto_dir, "ALTO input")
        _require_directory(source_dir, "input")
        if images_dir is not None:
            _require_directory(images_dir, "images input")

        alto_files = _directory_files(
            alto_dir,
            allowed_suffixes={".xml"},
        )
        image_files = (
            _directory_files(
                images_dir,
                allowed_suffixes=IMAGE_EXTENSIONS,
            )
            if images_dir is not None
            else None
        )
        input_files = _input_files(source_dir, parsed_format)
        document = self.process_files(
            alto_files=alto_files,
            input_files=input_files,
            json_output_dir=json_output_dir,
            input_format=parsed_format,
            image_files=image_files,
            render_output_dir=render_output_dir,
            fail_on_missing_alto=fail_on_missing_alto,
        )
        # Directory processing knows the source roots even when either
        # directory is empty.
        document.input_path = source_dir
        document.alto_path = alto_dir
        return document

    def process_files(
        self,
        alto_files: Sequence[str | os.PathLike[str]],
        input_files: Sequence[str | os.PathLike[str]],
        json_output_dir: str | os.PathLike[str] | None = None,
        *,
        input_format: InputFormat | str = InputFormat.JSON,
        image_files: Sequence[str | os.PathLike[str]] | None = None,
        image_sizes: Mapping[str, tuple[float, float]] | None = None,
        render_output_dir: str | os.PathLike[str] | None = None,
        fail_on_missing_alto: bool = False,
    ) -> AlignmentDocument:
        """Align explicitly supplied input and ALTO files by page key.

        Pages in the returned document follow ``input_files`` order. Files are
        paired by removing one final extension from each filename.

        Each page's geometry is scaled from pixels of the image it was
        measured on to ALTO coordinates when the sizes differ. The image's
        width and height are taken from ``image_sizes`` by page key, as they
        are, so a caller that knows them saves opening the images; a page
        without one there has its size read from its file in ``image_files``.
        ``image_files`` are also the images rendered when ``render_output_dir``
        is given.
        """

        if render_output_dir is not None and image_files is None:
            raise ValueError("render_output_dir requires image_files")

        parsed_format = self._validate_input_format(input_format)
        input_paths = tuple(Path(path) for path in input_files)
        alto_paths = tuple(Path(path) for path in alto_files)
        image_paths = (
            None
            if image_files is None
            else tuple(Path(path) for path in image_files)
        )
        output_dir = (
            None
            if json_output_dir is None
            else Path(json_output_dir)
        )
        render_dir = (
            None
            if render_output_dir is None
            else Path(render_output_dir)
        )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        if render_dir is not None:
            render_dir.mkdir(parents=True, exist_ok=True)

        input_by_key = _paths_by_key(
            input_paths,
            label=f"{parsed_format.value} input",
        )
        alto_by_key = _paths_by_key(alto_paths, label="ALTO")
        images_by_key = (
            _paths_by_key(image_paths, label="image")
            if image_paths is not None
            else {}
        )
        document = AlignmentDocument(
            alignment_mode=self.alignment_mode,
            pages=[],
            input_path=_shared_parent(input_paths),
            alto_path=_shared_parent(alto_paths),
        )

        for index, (page_key, input_path) in enumerate(
            input_by_key.items(),
            start=1,
        ):
            alto_path = alto_by_key.get(page_key)
            if alto_path is None:
                message = (
                    f"No ALTO XML found for input file {input_path.name}"
                )
                if fail_on_missing_alto:
                    raise FileNotFoundError(message)
                logger.warning(message)
                continue

            logger.info(
                "Processing %d/%d: %s with %s",
                index,
                len(input_by_key),
                input_path.name,
                alto_path.name,
            )
            page = self.read_input_page(
                input_path,
                parsed_format,
                page_key,
            )
            image_path = images_by_key.get(page_key)
            image_size = (
                None if image_sizes is None else image_sizes.get(page_key)
            )
            if image_size is not None:
                set_image_size(page, *image_size)
            elif image_path is not None:
                _set_image_size(page, image_path)
            elif image_paths is not None or image_sizes is not None:
                logger.warning(
                    "No image size for input file %s; its geometry is taken "
                    "as ALTO coordinates",
                    input_path.name,
                )
            if render_dir is not None and image_path is None:
                logger.warning(
                    "No source image found for input file %s; it is not "
                    "rendered",
                    input_path.name,
                )
            parsed_alto = self.alto_reader.read(alto_path)
            self._attach_alto(page, parsed_alto, alto_path)
            self.align_page(parsed_alto, page)
            if output_dir is not None:
                self.json_writer.write(
                    page,
                    output_dir / f"{page_key}.json",
                )
            document.pages.append(page)

            if render_dir is not None and image_path is not None:
                self.renderer.render(
                    image_path=image_path,
                    output_path=render_dir / image_path.name,
                    page=page,
                    output_text_source=self.render_text_source,
                    output_geometry_source=self.render_geometry_source,
                    output_geometry_format=self.render_geometry_format,
                )

        _validate_category_mappings(document)
        logger.info(
            "Processed %d/%d pages: regions=%d matched=%d unmatched=%d",
            len(document.pages),
            len(input_by_key),
            sum(len(page.regions) for page in document.pages),
            document.matched_count,
            document.unmatched_count,
        )
        return document

    def _validate_input_format(
        self,
        input_format: InputFormat | str,
    ) -> InputFormat:
        parsed = InputFormat(input_format)
        if parsed not in self.supported_input_formats:
            choices = ", ".join(item.value for item in self.supported_input_formats)
            raise ValueError(
                f"{type(self).__name__} does not support {parsed.value!r} "
                f"input; expected one of: {choices}"
            )
        return parsed

    @staticmethod
    def _attach_alto(
        page: AlignmentPage,
        alto_page: ALTOPage,
        alto_path: Path,
    ) -> None:
        """Record the ALTO page on the input page.

        When the page knows the size of the image its geometry was measured
        on, the geometry is then scaled to ALTO coordinates.
        """

        page.alto_file_path = alto_path
        page.alto_page_id = alto_page.page_id
        page.alto_width = alto_page.width
        page.alto_height = alto_page.height
        scale_input_geometry_to_alto(page)


def _set_image_size(page: AlignmentPage, image_path: Path) -> None:
    set_image_size(page, *read_image_size(image_path))


def add_common_cli_arguments(
    parser: argparse.ArgumentParser,
    *,
    input_formats: tuple[InputFormat, ...],
) -> None:
    parser.add_argument(
        "--alto-dir",
        required=True,
        help="Directory containing ALTO XML files",
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing input files",
    )
    parser.add_argument(
        "--input-format",
        choices=tuple(item.value for item in input_formats),
        default=InputFormat.JSON.value,
        help="Input format (default: json)",
    )
    parser.add_argument(
        "--json-output-dir",
        required=True,
        help="Directory for aligned output JSON files",
    )
    parser.add_argument(
        "--output-json-format",
        choices=JSON_OUTPUT_FORMAT_CHOICES,
        default="package",
        help="Output package or Label Studio JSON (default: package)",
    )
    parser.add_argument(
        "--label-studio-image-prefix",
        default=None,
        help="Image reference prefix for Label Studio output",
    )
    parser.add_argument(
        "--class-mapping-file",
        default=None,
        help="Optional UTF-8 JSON source-to-export class mapping",
    )
    parser.add_argument(
        "--output-alto-text-format",
        choices=ALTO_TEXT_FORMAT_CHOICES,
        default="space-separated",
        help="Format used to build alto_text (default: space-separated)",
    )
    parser.add_argument(
        "--output-alto-geometry-format",
        choices=tuple(item.value for item in OutputGeometryFormat),
        default=OutputGeometryFormat.BBOX.value,
        help="Format used to build alto_geometry (default: bbox)",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help=(
            "Optional directory of the images the input geometry was "
            "measured on; geometry is scaled to ALTO coordinates when an "
            "image and its ALTO page differ in size, and these images are "
            "rendered with --render-dir"
        ),
    )
    parser.add_argument(
        "--render-dir",
        default=None,
        help="Optional directory for rendered alignment visualizations",
    )
    parser.add_argument(
        "--render-font-size",
        type=int,
        default=36,
        help="Label font size of the renders (default: 36)",
    )
    parser.add_argument(
        "--render-field-names",
        action="store_true",
        help="Prefix render labels with the field name",
    )
    parser.add_argument(
        "--fail-on-missing-alto",
        action="store_true",
        help="Fail instead of skipping an input page without ALTO",
    )


def validate_common_cli_arguments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    if args.render_dir is not None and args.images_dir is None:
        parser.error("--render-dir requires --images-dir")
    if args.render_font_size <= 0:
        parser.error("--render-font-size must be positive")
    if (
        args.output_json_format == "label-studio"
        and (
            args.label_studio_image_prefix is None
            or not args.label_studio_image_prefix.strip()
        )
    ):
        parser.error(
            "--label-studio-image-prefix is required when "
            "--output-json-format=label-studio"
        )


def _page_key(path: Path) -> str:
    return path.stem if path.suffix else path.name


def _input_files(
    directory: Path,
    input_format: InputFormat,
) -> list[Path]:
    allowed_suffixes = {".json"} if input_format is InputFormat.JSON else None
    return _directory_files(
        directory,
        allowed_suffixes=allowed_suffixes,
    )


def _directory_files(
    directory: Path,
    *,
    allowed_suffixes: set[str] | None,
) -> list[Path]:
    return [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and (
            allowed_suffixes is None
            or path.suffix.lower() in allowed_suffixes
        )
    ]


def _paths_by_key(
    paths: Sequence[Path],
    *,
    label: str,
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{label} file not found: {path}")
        key = _page_key(path)
        if key in files:
            raise ValueError(
                f"Multiple {label} files resolve to page key {key!r}: "
                f"{files[key]} and {path}"
            )
        files[key] = path
    return files


def _shared_parent(paths: Sequence[Path]) -> Path | None:
    if not paths:
        return None
    parent = paths[0].parent
    return parent if all(path.parent == parent for path in paths) else None


def _require_directory(path: Path, label: str) -> None:
    if not path.is_dir():
        raise NotADirectoryError(f"{label} directory not found: {path}")


def _validate_category_mappings(document: AlignmentDocument) -> None:
    names_by_id: dict[int, str] = {}
    ids_by_name: dict[str, int] = {}
    for page in document.pages:
        for region in page.regions:
            if region.category_id is None:
                continue
            previous_name = names_by_id.setdefault(
                region.category_id,
                region.label,
            )
            previous_id = ids_by_name.setdefault(
                region.label,
                region.category_id,
            )
            if (
                previous_name != region.label
                or previous_id != region.category_id
            ):
                raise ValueError(
                    "Inconsistent category ID/name mapping across input pages"
                )
