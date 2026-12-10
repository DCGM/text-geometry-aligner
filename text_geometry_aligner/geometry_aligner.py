#!/usr/bin/env python3
"""Geometry-to-text alignment orchestration and CLI."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import text_geometry_aligner.base_aligner as base_aligner_module
from text_geometry_aligner.io_alto import ALTOPage, ALTOReader
from text_geometry_aligner.base_aligner import (
    AlignmentPageWriter,
    BaseAligner,
    add_common_cli_arguments,
    validate_common_cli_arguments,
)
from text_geometry_aligner.geometry_building import (
    GeometryBuilder,
    validate_geometry_format,
)
from text_geometry_aligner.geometry_matching import (
    GeometryOverlapCalculator,
    GeometryOverlapStrategy,
    GeometryWordAssigner,
    WordAssignmentStrategy,
    create_overlap_calculator,
    create_word_assigner,
)
from text_geometry_aligner.io_json import (
    AlignmentJSONWriter,
    JSONGeometryReader,
)
from text_geometry_aligner.io_label_studio import LabelStudioWriter
from text_geometry_aligner.io_yolo import YOLOReader
from text_geometry_aligner.label_mapping import LabelMapper
from text_geometry_aligner.models import (
    AlignmentDocument,
    AlignmentMode,
    AlignmentPage,
    AlignmentWord,
    InputFormat,
    OutputGeometryFormat,
    OutputGeometrySource,
    OutputTextSource,
    _format_json_path,
)
from text_geometry_aligner.rendering import AlignmentRenderer
from text_geometry_aligner.scaling import set_image_size
from text_geometry_aligner.text_building import (
    TextBuilder,
)
from text_geometry_aligner.utils import _parse_logging_level

logger = logging.getLogger(__name__)

class GeometryAligner(BaseAligner):
    """Align input geometry to ALTO and enrich the shared hierarchy."""

    alignment_mode = AlignmentMode.GEOMETRY
    supported_input_formats = (InputFormat.JSON, InputFormat.YOLO)

    def __init__(
        self,
        *,
        geometry_suffix: str = "_bbox",
        minimum_overlap_coverage: float = 0.65,
        overlap_strategy: GeometryOverlapStrategy | str = (
            GeometryOverlapStrategy.BIDIRECTIONAL_CONTAINMENT
        ),
        word_assignment_strategy: WordAssignmentStrategy | str = (
            WordAssignmentStrategy.GREATEST_COVERAGE
        ),
        overwrite_existing_text: bool = False,
        output_geometry_source: OutputGeometrySource | str = (
            OutputGeometrySource.INPUT
        ),
        output_geometry_format: OutputGeometryFormat | str = (
            OutputGeometryFormat.BBOX
        ),
        overlap_calculator: GeometryOverlapCalculator | None = None,
        word_assigner: GeometryWordAssigner | None = None,
        text_builder: TextBuilder | None = None,
        geometry_builder: GeometryBuilder | None = None,
        alto_reader: ALTOReader | None = None,
        json_reader: JSONGeometryReader | None = None,
        json_writer: AlignmentPageWriter | None = None,
        renderer: AlignmentRenderer | None = None,
        yolo_reader: YOLOReader | None = None,
        label_mapper: LabelMapper | None = None,
    ):
        if not geometry_suffix:
            raise ValueError("geometry_suffix must not be empty")
        if label_mapper is not None and (
            json_reader is not None or yolo_reader is not None
        ):
            raise ValueError(
                "label_mapper cannot be combined with custom input readers; "
                "configure the readers with the mapper instead"
            )
        if not 0.0 <= minimum_overlap_coverage <= 1.0:
            raise ValueError(
                "minimum_overlap_coverage must be within [0, 1]"
            )
        resolved_json_writer = json_writer or AlignmentJSONWriter(
            alignment_mode=self.alignment_mode,
            geometry_suffix=geometry_suffix,
            output_geometry_format=output_geometry_format,
            output_text_source=OutputTextSource.ALTO,
            output_geometry_source=output_geometry_source,
        )
        super().__init__(
            alto_reader=alto_reader,
            json_writer=resolved_json_writer,
            output_geometry_format=output_geometry_format,
            geometry_builder=geometry_builder,
            text_builder=text_builder,
            renderer=renderer,
        )
        self.geometry_suffix = geometry_suffix
        self.minimum_overlap_coverage = minimum_overlap_coverage
        self.overlap_strategy = GeometryOverlapStrategy(overlap_strategy)
        self.overwrite_existing_text = overwrite_existing_text
        self.output_geometry_source = OutputGeometrySource(
            output_geometry_source
        )
        self.overlap_calculator = overlap_calculator
        self.word_assignment_strategy = WordAssignmentStrategy(
            word_assignment_strategy
        )
        self.word_assigner = word_assigner or create_word_assigner(
            self.word_assignment_strategy
        )
        self.json_reader = json_reader or JSONGeometryReader(
            geometry_suffix=geometry_suffix,
            overwrite_existing_text=overwrite_existing_text,
            label_mapper=label_mapper,
        )
        self.yolo_reader = yolo_reader or YOLOReader(
            label_mapper=label_mapper
        )

    @property
    def render_text_source(self) -> OutputTextSource:
        return OutputTextSource.ALTO

    @property
    def render_geometry_source(self) -> OutputGeometrySource:
        return self.output_geometry_source

    def read_input_page(
        self,
        input_file: Path,
        input_format: InputFormat,
        page_key: str,
    ) -> AlignmentPage:
        if input_format is InputFormat.YOLO:
            return self.yolo_reader.read(
                input_file,
                page_key=page_key,
            )
        return self.json_reader.read(
            input_file,
            page_key=page_key,
        )

    def align_data(
        self,
        alto_page: ALTOPage,
        input_data: Any,
        *,
        image_size: tuple[float, float] | None = None,
    ) -> AlignmentDocument:
        """Align loaded geometry JSON and return a one-page document.

        ``image_size`` is the width and height of the image the geometry was
        measured on; the geometry is scaled from its pixels to ALTO
        coordinates when the sizes differ. Without it the geometry is taken
        as ALTO coordinates.
        """

        page = self.json_reader.from_data(
            input_data,
            page_key="page",
        )
        if image_size is not None:
            set_image_size(page, *image_size)
        self._attach_alto(page, alto_page, alto_page.source_path)
        self.align_page(alto_page, page)
        return AlignmentDocument(
            alignment_mode=self.alignment_mode,
            pages=[page],
        )

    def align_page(
        self,
        alto_page: ALTOPage,
        page: AlignmentPage,
    ) -> AlignmentPage:
        regions = page.regions
        if not regions:
            return page
        calculator = self.overlap_calculator or create_overlap_calculator(
            regions
        )
        overlaps = calculator.calculate(
            regions,
            alto_page.words,
            self.minimum_overlap_coverage,
            self.overlap_strategy,
        )
        assignments = self.word_assigner.assign(
            regions,
            alto_page.words,
            overlaps,
        )
        regions_by_id = {
            region.region_id: region for region in regions
        }
        words_by_index = {
            word.index: word for word in alto_page.words
        }

        for assignment in assignments:
            region = regions_by_id[assignment.region_id]
            words = tuple(
                words_by_index[overlap.word_index]
                for overlap in assignment.overlaps
            )
            if words:
                alto_text = self.text_builder.build(words)
                if alto_text is not None:
                    region.words = [
                        AlignmentWord(
                            word_index=word.index,
                            text=word.text,
                            bbox=word.bbox,
                            word_coverage=overlap.word_coverage,
                            input_geometry_coverage=(
                                overlap.input_geometry_coverage
                            ),
                            overlap_score=overlap.overlap_score,
                            line_index=word.line_index,
                            block_index=word.block_index,
                            alto_word_id=word.alto_word_id,
                            alto_line_id=word.alto_line_id,
                            alto_block_id=word.alto_block_id,
                        )
                        for word, overlap in zip(
                            words,
                            assignment.overlaps,
                        )
                    ]
                    region.alto_text = alto_text
                    alto_geometry = self.geometry_builder.build(words)
                    validate_geometry_format(
                        alto_geometry,
                        self.output_geometry_format,
                    )
                    region.alto_geometry = alto_geometry
                    region.alignment_score = (
                        sum(
                            overlap.overlap_score
                            for overlap in assignment.overlaps
                        )
                        / len(assignment.overlaps)
                    )
            if not region.matched:
                logger.warning(
                    "No ALTO words matched geometry at %s",
                    _format_json_path(region.json_geometry_path or ()),
                )
                continue
            logger.info(
                "Matched geometry %s to %d words (%r), average "
                "overlap=%.4f",
                _format_json_path(region.json_geometry_path or ()),
                len(region.words or ()),
                region.alto_text,
                region.alignment_score or 0.0,
            )

        logger.info(
            "Geometry alignment summary: regions=%d matched=%d unmatched=%d",
            len(regions),
            page.matched_count,
            page.unmatched_count,
        )
        return page

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract ALTO text using JSON or YOLO geometry."
    )
    add_common_cli_arguments(
        parser,
        input_formats=GeometryAligner.supported_input_formats,
    )
    parser.add_argument(
        "--geometry-suffix",
        default="_bbox",
        help="Suffix identifying geometry keys in JSON input",
    )
    parser.add_argument(
        "--minimum-overlap-coverage",
        type=float,
        default=0.65,
        help="Minimum geometry/word overlap coverage (default: 0.65)",
    )
    parser.add_argument(
        "--overlap-strategy",
        choices=tuple(item.value for item in GeometryOverlapStrategy),
        default=GeometryOverlapStrategy.BIDIRECTIONAL_CONTAINMENT.value,
        help=(
            "Geometry/word overlap scoring strategy "
            "(default: bidirectional-containment)"
        ),
    )
    parser.add_argument(
        "--word-assignment-strategy",
        choices=tuple(item.value for item in WordAssignmentStrategy),
        default=WordAssignmentStrategy.GREATEST_COVERAGE.value,
        help="Shared-word resolution strategy",
    )
    parser.add_argument(
        "--output-geometry-source",
        choices=tuple(item.value for item in OutputGeometrySource),
        default=OutputGeometrySource.INPUT.value,
        help="Use input or ALTO-derived geometry (default: input)",
    )
    parser.add_argument(
        "--overwrite-existing-text",
        action="store_true",
        help="Process and replace existing JSON text destinations",
    )
    parser.add_argument(
        "--logging-level",
        type=_parse_logging_level,
        default=logging.INFO,
        help="Logging level (default: INFO)",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    validate_common_cli_arguments(parser, args)
    logging.basicConfig(
        level=args.logging_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    try:
        label_mapper = (
            None
            if args.class_mapping_file is None
            else LabelMapper.from_file(args.class_mapping_file)
        )
        json_writer = (
            LabelStudioWriter(
                alignment_mode=AlignmentMode.GEOMETRY,
                image_prefix=args.label_studio_image_prefix,
                output_text_source=OutputTextSource.ALTO,
                output_geometry_source=args.output_geometry_source,
            )
            if args.output_json_format == "label-studio"
            else None
        )
        aligner = GeometryAligner(
            geometry_suffix=args.geometry_suffix,
            minimum_overlap_coverage=args.minimum_overlap_coverage,
            overlap_strategy=args.overlap_strategy,
            word_assignment_strategy=args.word_assignment_strategy,
            overwrite_existing_text=args.overwrite_existing_text,
            output_geometry_source=args.output_geometry_source,
            output_geometry_format=args.output_alto_geometry_format,
            text_builder=base_aligner_module._build_text_builder(
                args.output_alto_text_format
            ),
            geometry_builder=base_aligner_module._build_geometry_builder(
                OutputGeometryFormat(args.output_alto_geometry_format)
            ),
            json_writer=json_writer,
            renderer=base_aligner_module._build_renderer(args),
            label_mapper=label_mapper,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    aligner.process_directories(
        alto_input_dir=args.alto_dir,
        input_dir=args.input_dir,
        json_output_dir=args.json_output_dir,
        input_format=args.input_format,
        images_input_dir=args.images_dir,
        render_output_dir=args.render_dir,
        fail_on_missing_alto=args.fail_on_missing_alto,
    )


if __name__ == "__main__":
    main()
