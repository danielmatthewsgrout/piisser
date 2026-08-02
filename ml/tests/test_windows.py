from itertools import pairwise

import numpy as np
import pytest

from piisser_ml.windows import Window, make_windows, merge_probabilities


def test_make_windows_returns_empty_for_empty_input() -> None:
    assert make_windows(0) == ()


def test_make_windows_returns_one_window_for_short_input() -> None:
    assert make_windows(200) == (Window(start=0, end=200),)


def test_make_windows_overlaps_513_byte_input() -> None:
    assert make_windows(513) == (
        Window(start=0, end=512),
        Window(start=384, end=513),
    )


def test_windows_cover_input_with_overlap() -> None:
    windows = make_windows(900, size=512, overlap=128)
    assert windows == (
        Window(start=0, end=512),
        Window(start=384, end=896),
        Window(start=768, end=900),
    )
    assert all(
        left.end - right.start == 128
        for left, right in pairwise(windows)
    )
    assert {position for window in windows for position in range(window.start, window.end)} == set(
        range(900)
    )


@pytest.mark.parametrize(
    ("length", "size", "overlap"),
    (
        (-1, 512, 128),
        (1, 0, 0),
        (1, 512, -1),
        (1, 512, 512),
    ),
)
def test_make_windows_rejects_invalid_settings(
    length: int,
    size: int,
    overlap: int,
) -> None:
    with pytest.raises(ValueError, match="invalid window settings"):
        make_windows(length, size=size, overlap=overlap)


def test_merge_probabilities_averages_overlap() -> None:
    windows = (Window(0, 3), Window(2, 5))
    values = (
        np.array([[1.0], [1.0], [1.0]]),
        np.array([[3.0], [3.0], [3.0]]),
    )
    merged = merge_probabilities(windows, values, 5)
    assert merged.dtype == np.float32
    assert merged.ravel().tolist() == [1.0, 1.0, 2.0, 3.0, 3.0]


def test_merge_probabilities_rejects_value_count_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        merge_probabilities((Window(0, 2),), (), 2)


def test_merge_probabilities_rejects_window_length_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        merge_probabilities(
            (Window(0, 3),),
            (np.ones((2, 1), dtype=np.float32),),
            3,
        )


def test_merge_probabilities_rejects_column_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        merge_probabilities(
            (Window(0, 2), Window(2, 4)),
            (
                np.ones((2, 1), dtype=np.float32),
                np.ones((2, 2), dtype=np.float32),
            ),
            4,
        )


def test_merge_probabilities_rejects_incomplete_coverage() -> None:
    with pytest.raises(ValueError, match="coverage"):
        merge_probabilities(
            (Window(0, 2), Window(3, 5)),
            (
                np.ones((2, 1), dtype=np.float32),
                np.ones((2, 1), dtype=np.float32),
            ),
            5,
        )
