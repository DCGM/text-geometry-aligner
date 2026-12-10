"""Tests for scaling input geometry from image pixels to ALTO coordinates."""

import logging
from pathlib import Path

import pytest
from PIL import Image

import text_geometry_aligner as alignment
from text_geometry_aligner import base_aligner as base_aligner_module
from text_geometry_aligner.base_aligner import (
    add_common_cli_arguments,
    validate_common_cli_arguments,
)
from text_geometry_aligner.models import InputFormat
from text_geometry_aligner.scaling import (
    read_image_size,
    scale_geometry,
    scale_input_geometry_to_alto,
    set_image_size,
)

# An ALTO page of 2000x3000 with two words on one line; the image the
# detections come from is half its size, 1000x1500.
ALTO_XML = """<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout>
    <Page ID="p1" WIDTH="{width}" HEIGHT="{height}">
      <PrintSpace>
        <TextBlock ID="b1">
          <TextLine ID="l1">
            <String ID="w1" CONTENT="LEFT" HPOS="200" VPOS="400"
                    WIDTH="400" HEIGHT="100"/>
            <String ID="w2" CONTENT="RIGHT" HPOS="1200" VPOS="400"
                    WIDTH="400" HEIGHT="100"/>
          </TextLine>
        </TextBlock>
      </PrintSpace>
    </Page>
  </Layout>
</alto>
"""

# Boxes around the words in the pixels of the 1000x1500 image, as
# center-based YOLO detections: LEFT at x 100..300, RIGHT at x 600..800.
YOLO_LABELS = (
    "0 200 225 200 50 0.9 Left\n"
    "1 700 225 200 50 0.8 Right\n"
)


def _write_alto(path: Path, width="2000", height="3000") -> Path:
    path.write_text(
        ALTO_XML.format(width=width, height=height),
        encoding="utf-8",
    )
    return path


def _write_image(path: Path, size=(1000, 1500)) -> Path:
    Image.new("RGB", size, "white").save(path)
    return path


@pytest.fixture
def page_files(tmp_path: Path) -> dict[str, Path]:
    for name in ("alto", "yolo", "images"):
        (tmp_path / name).mkdir()
    (tmp_path / "yolo" / "page.txt").write_text(YOLO_LABELS, encoding="utf-8")
    return {
        "alto": _write_alto(tmp_path / "alto" / "page.xml"),
        "yolo": tmp_path / "yolo" / "page.txt",
        "image": _write_image(tmp_path / "images" / "page.png"),
        "root": tmp_path,
    }


def _texts(page: alignment.AlignmentPage) -> dict[str, str | None]:
    return {region.label: region.alto_text for region in page.regions}


def test_unscaled_image_pixels_miss_the_words(page_files) -> None:
    document = alignment.GeometryAligner().process_file(
        alto_file=page_files["alto"],
        input_file=page_files["yolo"],
        input_format=InputFormat.YOLO,
    )

    page = document.pages[0]
    assert _texts(page) == {"Left": None, "Right": None}
    assert page.image_width is None
    assert page.input_geometry_scale is None


def test_process_file_scales_geometry_by_the_image_size(page_files) -> None:
    document = alignment.GeometryAligner().process_file(
        alto_file=page_files["alto"],
        input_file=page_files["yolo"],
        input_format=InputFormat.YOLO,
        image_file=page_files["image"],
    )

    page = document.pages[0]
    assert _texts(page) == {"Left": "LEFT", "Right": "RIGHT"}
    assert (page.image_width, page.image_height) == (1000, 1500)
    assert page.input_geometry_scale == (2.0, 2.0)
    left = page.regions[0].input_geometry
    assert left == alignment.BoundingBox(200, 400, 400, 100)
    assert page.regions[0].input_geometry_confidence == pytest.approx(0.9)


def test_process_files_scales_each_page_by_its_own_image(
    page_files,
) -> None:
    root = page_files["root"]
    (root / "yolo" / "same.txt").write_text(
        "0 400 450 400 100 0.9 Left\n",
        encoding="utf-8",
    )
    _write_alto(root / "alto" / "same.xml")
    _write_image(root / "images" / "same.png", size=(2000, 3000))

    document = alignment.GeometryAligner().process_files(
        alto_files=[page_files["alto"], root / "alto" / "same.xml"],
        input_files=[page_files["yolo"], root / "yolo" / "same.txt"],
        input_format=InputFormat.YOLO,
        image_files=[page_files["image"], root / "images" / "same.png"],
    )

    scaled, same = document.pages
    assert _texts(scaled) == {"Left": "LEFT", "Right": "RIGHT"}
    assert scaled.input_geometry_scale == (2.0, 2.0)
    assert _texts(same) == {"Left": "LEFT"}
    assert same.input_geometry_scale == (1.0, 1.0)
    assert same.regions[0].input_geometry == alignment.BoundingBox(
        200, 400, 400, 100
    )


def test_process_files_warns_for_a_page_without_image(
    page_files,
    caplog,
) -> None:
    other_image = _write_image(page_files["root"] / "images" / "other.png")

    with caplog.at_level(logging.WARNING):
        document = alignment.GeometryAligner().process_files(
            alto_files=[page_files["alto"]],
            input_files=[page_files["yolo"]],
            input_format=InputFormat.YOLO,
            image_files=[other_image],
        )

    assert document.pages[0].input_geometry_scale is None
    assert "taken as ALTO coordinates" in caplog.text
    assert "not rendered" not in caplog.text


def test_process_directories_reads_sizes_without_rendering(page_files) -> None:
    root = page_files["root"]
    document = alignment.GeometryAligner().process_directories(
        alto_input_dir=root / "alto",
        input_dir=root / "yolo",
        input_format=InputFormat.YOLO,
        images_input_dir=root / "images",
    )

    assert _texts(document.pages[0]) == {"Left": "LEFT", "Right": "RIGHT"}


def test_rendering_still_requires_images(page_files) -> None:
    aligner = alignment.GeometryAligner()
    root = page_files["root"]
    with pytest.raises(ValueError, match="requires image_file"):
        aligner.process_file(
            alto_file=page_files["alto"],
            input_file=page_files["yolo"],
            input_format=InputFormat.YOLO,
            render_output_file=root / "render.png",
        )
    with pytest.raises(ValueError, match="requires image_files"):
        aligner.process_files(
            alto_files=[page_files["alto"]],
            input_files=[page_files["yolo"]],
            input_format=InputFormat.YOLO,
            render_output_dir=root / "rendered",
        )
    with pytest.raises(ValueError, match="requires images_input_dir"):
        aligner.process_directories(
            alto_input_dir=root / "alto",
            input_dir=root / "yolo",
            input_format=InputFormat.YOLO,
            render_output_dir=root / "rendered",
        )


def test_rendering_draws_scaled_geometry_on_the_image(page_files) -> None:
    render_path = page_files["root"] / "render.png"
    alignment.GeometryAligner().process_file(
        alto_file=page_files["alto"],
        input_file=page_files["yolo"],
        input_format=InputFormat.YOLO,
        image_file=page_files["image"],
        render_output_file=render_path,
    )

    with Image.open(render_path) as rendered:
        assert rendered.size == (1000, 1500)
        # The outline of the LEFT box (x 100..300, y 200..250 in the image)
        # is drawn where the detector found it.
        assert rendered.getpixel((100, 225)) != (255, 255, 255)
        assert rendered.getpixel((200, 600)) == (255, 255, 255)


def test_align_data_scales_by_the_given_image_size() -> None:
    alto_page = alignment.ALTOPage(
        source_path=Path("page.xml"),
        words=(
            alignment.ALTOWord(
                index=0,
                text="WORD",
                bbox=alignment.BoundingBox(200, 400, 400, 100),
            ),
        ),
        width=2000,
        height=3000,
    )
    data = {"value_bbox": {"x": 100, "y": 200, "width": 200, "height": 50}}
    aligner = alignment.GeometryAligner()

    assert aligner.align_data(alto_page, data).pages[0].regions[0].alto_text is None
    page = aligner.align_data(
        alto_page,
        data,
        image_size=(1000, 1500),
    ).pages[0]
    assert page.regions[0].alto_text == "WORD"
    assert page.regions[0].input_geometry == alignment.BoundingBox(
        200, 400, 400, 100
    )
    # The input JSON is written back with its own values as given.
    assert aligner.json_writer.to_data(page) == {
        "value": "WORD",
        "value_bbox": data["value_bbox"],
    }


def test_yolo_output_reports_geometry_in_alto_coordinates(page_files) -> None:
    aligner = alignment.GeometryAligner()
    document = aligner.process_file(
        alto_file=page_files["alto"],
        input_file=page_files["yolo"],
        input_format=InputFormat.YOLO,
        image_file=page_files["image"],
    )

    output = aligner.json_writer.to_data(document.pages[0])
    assert output["Left"] == ["LEFT"]
    assert output["Left_bbox"] == [
        {"x": 200, "y": 400, "width": 400, "height": 100}
    ]


def test_alto_without_page_size_is_left_unscaled(page_files, caplog) -> None:
    alto = _write_alto(page_files["alto"], width="", height="")
    alto.write_text(
        alto.read_text(encoding="utf-8").replace(' WIDTH="" HEIGHT=""', ""),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        document = alignment.GeometryAligner().process_file(
            alto_file=alto,
            input_file=page_files["yolo"],
            input_format=InputFormat.YOLO,
            image_file=page_files["image"],
        )

    page = document.pages[0]
    assert page.input_geometry_scale is None
    assert page.regions[0].input_geometry == alignment.BoundingBox(
        100, 200, 200, 50
    )
    assert "ALTO page size is missing" in caplog.text


def _alignment_page(**sizes) -> alignment.AlignmentPage:
    return alignment.AlignmentPage(
        page_key="page",
        input_format=InputFormat.JSON,
        regions=[
            alignment.AlignmentRegion(
                region_id=0,
                label="box",
                input_geometry=alignment.BoundingBox(10, 20, 30, 40),
            ),
            alignment.AlignmentRegion(
                region_id=1,
                label="polygon",
                input_geometry=alignment.Polygon(
                    ((10, 10), (30, 10), (30, 20), (10, 10))
                ),
            ),
            alignment.AlignmentRegion(region_id=2, label="none"),
        ],
        **sizes,
    )


def test_scaling_is_per_axis_and_applied_once(caplog) -> None:
    page = _alignment_page(
        image_width=100,
        image_height=200,
        alto_width=300,
        alto_height=400,
    )

    with caplog.at_level(logging.WARNING):
        scale_input_geometry_to_alto(page)
        scale_input_geometry_to_alto(page)

    box, polygon, empty = page.regions
    assert page.input_geometry_scale == (3.0, 2.0)
    assert box.input_geometry == alignment.BoundingBox(30, 40, 90, 80)
    assert polygon.input_geometry == alignment.Polygon(
        ((30, 20), (90, 20), (90, 40), (30, 20))
    )
    assert empty.input_geometry is None
    assert "aspect ratios differ" in caplog.text
    with pytest.raises(ValueError, match="already scaled"):
        set_image_size(page, 100, 200)


def test_same_aspect_ratio_logs_no_warning(caplog) -> None:
    page = _alignment_page(
        image_width=1000,
        image_height=1500,
        alto_width=2000,
        alto_height=3002,
    )

    with caplog.at_level(logging.WARNING):
        scale_input_geometry_to_alto(page)

    assert page.input_geometry_scale is not None
    assert not caplog.records


def test_scale_geometry_keeps_polygon_closed() -> None:
    polygon = alignment.Polygon(((0, 0), (1, 0), (1, 1), (0, 0)))
    scaled = scale_geometry(polygon, 2, 3)
    assert scaled.points[0] == scaled.points[-1] == (0, 0)
    assert scaled.points[2] == (2, 3)


@pytest.mark.parametrize(
    "size", [(0, 10), (10, -1), (float("nan"), 10), (True, 10)]
)
def test_invalid_image_sizes_are_rejected(size) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        set_image_size(_alignment_page(), *size)


def test_page_rejects_a_non_positive_image_size() -> None:
    with pytest.raises(ValueError, match="image_width must be positive"):
        _alignment_page(image_width=0, image_height=10)


def test_read_image_size(tmp_path: Path) -> None:
    assert read_image_size(_write_image(tmp_path / "a.png", (7, 9))) == (7, 9)
    (tmp_path / "broken.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="could not read image"):
        read_image_size(tmp_path / "broken.png")


def test_cli_accepts_images_without_render_dir() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_common_cli_arguments(
        parser,
        input_formats=alignment.GeometryAligner.supported_input_formats,
    )
    base = ["--alto-dir", "a", "--input-dir", "i", "--json-output-dir", "o"]

    args = parser.parse_args(base + ["--images-dir", "img"])
    validate_common_cli_arguments(parser, args)

    args = parser.parse_args(base + ["--render-dir", "r"])
    with pytest.raises(SystemExit):
        validate_common_cli_arguments(parser, args)


def test_given_image_sizes_are_used_without_opening_images(
    page_files,
    monkeypatch,
) -> None:
    def no_reading(path):
        raise AssertionError(f"image opened: {path}")

    monkeypatch.setattr(base_aligner_module, "read_image_size", no_reading)
    aligner = alignment.GeometryAligner()

    document = aligner.process_files(
        alto_files=[page_files["alto"]],
        input_files=[page_files["yolo"]],
        input_format=InputFormat.YOLO,
        image_sizes={"page": (1000, 1500)},
    )
    single = aligner.process_file(
        alto_file=page_files["alto"],
        input_file=page_files["yolo"],
        input_format=InputFormat.YOLO,
        image_size=(1000, 1500),
    )

    for page in (document.pages[0], single.pages[0]):
        assert _texts(page) == {"Left": "LEFT", "Right": "RIGHT"}
        assert page.input_geometry_scale == (2.0, 2.0)


def test_a_given_size_wins_over_the_image_file(page_files) -> None:
    document = alignment.GeometryAligner().process_files(
        alto_files=[page_files["alto"]],
        input_files=[page_files["yolo"]],
        input_format=InputFormat.YOLO,
        image_files=[page_files["image"]],
        image_sizes={"page": (2000, 3000)},
    )

    page = document.pages[0]
    assert (page.image_width, page.image_height) == (2000, 3000)
    assert page.input_geometry_scale == (1.0, 1.0)


def test_a_page_missing_from_image_sizes_is_read_from_its_file_or_warned(
    page_files,
    caplog,
) -> None:
    aligner = alignment.GeometryAligner()
    with_file = aligner.process_files(
        alto_files=[page_files["alto"]],
        input_files=[page_files["yolo"]],
        input_format=InputFormat.YOLO,
        image_files=[page_files["image"]],
        image_sizes={},
    )
    assert with_file.pages[0].input_geometry_scale == (2.0, 2.0)

    with caplog.at_level(logging.WARNING):
        without = aligner.process_files(
            alto_files=[page_files["alto"]],
            input_files=[page_files["yolo"]],
            input_format=InputFormat.YOLO,
            image_sizes={"other": (1, 1)},
        )
    assert without.pages[0].input_geometry_scale is None
    assert "No image size for input file page.txt" in caplog.text
