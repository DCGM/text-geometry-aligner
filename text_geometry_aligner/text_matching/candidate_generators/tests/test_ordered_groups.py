"""Ordered record anchors without imposing a sequence on their fields."""
from pathlib import Path

import pytest
import text_geometry_aligner as alignment


def _generate(data, words, normalizer):
    regions = alignment.JSONTextReader().from_data(data).regions
    for region in regions:
        region.input_text_normalized = normalizer.normalize(str(region.input_text))
    page = alignment.ALTOPage(source_path=Path('test.xml'), words=tuple(
        alignment.ALTOWord(index=i, text=text, bbox=alignment.BoundingBox(x, y, 9, 10))
        for i, (text, x, y) in enumerate(words)))
    generator = alignment.OrderedGroupsCandidateGenerator(alignment.ExactTextCandidateGenerator())
    return generator.generate(regions, alignment.ALTOTextIndex(page, normalizer))


def test_number_before_title_does_not_follow_json_field_order(lowercase_normalizer):
    candidates = _generate({'entries': [{'title': 'Alpha', 'page': '1'},
                                         {'title': 'Beta', 'page': '2'}]},
        [('1', 100, 0), ('Alpha', 0, 0), ('2', 100, 20), ('Beta', 0, 20)], lowercase_normalizer)
    assert {(c.json_text_path[1:], c.start_word) for c in candidates} == {
        ((0, 'title'), 1), ((0, 'page'), 0), ((1, 'title'), 3), ((1, 'page'), 2)}


def test_separate_number_ocr_block_does_not_require_entry_intervals(lowercase_normalizer):
    candidates = _generate({'entries': [{'title': 'Alpha', 'page': '1'},
                                         {'title': 'Beta', 'page': '2'}]},
        [('Alpha', 0, 0), ('Beta', 0, 20), ('1', 100, 0), ('2', 100, 20)], lowercase_normalizer)
    assert len(candidates) == 4
    assert {c.start_word for c in candidates if c.json_text_path[1] == 0} == {0, 2}
    assert {c.start_word for c in candidates if c.json_text_path[1] == 1} == {1, 3}


def test_repeated_titles_follow_entry_order_and_fields_use_local_context(lowercase_normalizer):
    candidates = _generate({'entries': [{'title': 'Repeat', 'page': '7'},
                                         {'title': 'Repeat', 'page': '7'}]},
        [('Repeat', 0, 0), ('7', 100, 0), ('Repeat', 0, 20), ('7', 100, 20)], lowercase_normalizer)
    assert {c.start_word for c in candidates if c.json_text_path[1] == 0} == {0, 1}
    assert {c.start_word for c in candidates if c.json_text_path[1] == 1} == {2, 3}


def test_unmatched_entry_does_not_prevent_later_anchors(lowercase_normalizer):
    candidates = _generate({'entries': [{'title': 'Alpha'}, {'title': 'Missing'}, {'title': 'Beta'}]},
        [('Alpha', 0, 0), ('Beta', 0, 20)], lowercase_normalizer)
    assert [(c.json_text_path[1], c.start_word) for c in candidates] == [(0, 0), (2, 1)]


@pytest.mark.parametrize('depth', [0, -1, True, 1.5])
def test_group_depth_must_be_positive_integer(depth):
    with pytest.raises(ValueError, match='positive integer'):
        alignment.OrderedGroupsCandidateGenerator(alignment.ExactTextCandidateGenerator(), group_depth=depth)


def test_cli_builds_the_optional_generator():
    from text_geometry_aligner.text_aligner import build_argument_parser, _build_candidate_generator
    args = build_argument_parser().parse_args(['--input-dir', 'in', '--alto-dir', 'alto',
        '--json-output-dir', 'out', '--candidate-generator', 'ordered-groups', '--ordered-group-depth', '2'])
    assert isinstance(_build_candidate_generator(args), alignment.OrderedGroupsCandidateGenerator)


def test_anchor_surrounded_by_long_intervening_text_is_not_dropped(lowercase_normalizer):
    # Reproduces the TOC failure mode where global character-level editops
    # scattered anchor characters across intervening translated titles/authors.
    data = {
        'entries': [
            {'title': 'Editorial Note', 'page': '3'},
            {
                'title': 'World Unity as the Only Future for Modernity',
                'author': 'Anna Elisabeth Keim',
                'page': '17',
            },
            {'title': 'Book Reviews and Notices', 'page': '45'},
        ]
    }
    words = [
        ('Editorial', 0, 0), ('Note', 20, 0), ('3', 100, 0),
        ('Some', 0, 10), ('long', 15, 10), ('unmatched', 30, 10), ('header', 50, 10),
        ('Anna', 0, 20), ('Elisabeth', 15, 20), ('Keim', 40, 20),
        ('World', 0, 30), ('Unity', 15, 30), ('as', 30, 30), ('the', 40, 30),
        ('Only', 50, 30), ('Future', 65, 30), ('for', 80, 30), ('Modernity', 90, 30),
        ('17', 120, 30),
        ('Svetova', 0, 40), ('jednota', 20, 40), ('jako', 40, 40),
        ('jedina', 55, 40), ('budoucnost', 75, 40), ('modernity', 95, 40),
        ('Book', 0, 50), ('Reviews', 15, 50), ('and', 35, 50), ('Notices', 50, 50),
        ('45', 100, 50),
    ]
    candidates = _generate(data, words, lowercase_normalizer)
    by_path = {c.json_text_path[1:]: c.start_word for c in candidates}
    assert by_path[(0, 'title')] == 0
    assert by_path[(1, 'title')] == 10
    assert by_path[(1, 'author')] == 7
    assert by_path[(1, 'page')] == 18
    assert by_path[(2, 'title')] == 25


def test_single_out_of_order_anchor_does_not_drop_in_order_anchors(lowercase_normalizer):
    data = {
        'entries': [
            {'title': 'VeryLongOutOfOrderTitle'},
            {'title': 'Second'},
            {'title': 'Third'},
        ]
    }
    # Group 0 appears AFTER groups 1 and 2; DP keeps the 2-group chain (1, 2)
    # rather than letting the single longer out-of-order anchor wipe them out.
    words = [('Second', 0, 0), ('Third', 0, 20), ('VeryLongOutOfOrderTitle', 0, 40)]
    candidates = _generate(data, words, lowercase_normalizer)
    assert {(c.json_text_path[1], c.start_word) for c in candidates} == {(1, 0), (2, 1)}


def test_out_of_order_middle_anchor_cannot_violate_monotonic_order(lowercase_normalizer):
    data = {
        'entries': [
            {'title': 'First'},
            {'title': 'Middle'},
            {'title': 'Third'},
            {'title': 'Fourth'},
        ]
    }
    # Middle appears after Fourth, so keeping First, Third, Fourth (3 groups)
    # strictly beats any chain including Middle (at most 2 groups).
    words = [('First', 0, 0), ('Third', 0, 20), ('Fourth', 0, 40), ('Middle', 0, 60)]
    candidates = _generate(data, words, lowercase_normalizer)
    assert {(c.json_text_path[1], c.start_word) for c in candidates} == {
        (0, 0), (2, 1), (3, 2)
    }

