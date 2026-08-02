from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Window:
    start: int
    end: int


def make_windows(
    length: int,
    size: int = 512,
    overlap: int = 128,
) -> tuple[Window, ...]:
    if length < 0 or size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("invalid window settings")
    if length == 0:
        return ()

    step = size - overlap
    windows = []
    start = 0
    while start < length:
        end = min(start + size, length)
        windows.append(Window(start, end))
        if end == length:
            break
        start += step
    return tuple(windows)


def merge_probabilities(
    windows: tuple[Window, ...],
    values: tuple[np.ndarray, ...],
    text_length: int,
) -> np.ndarray:
    if len(windows) != len(values):
        raise ValueError("window and value shape mismatch")
    if not values:
        if text_length != 0:
            raise ValueError("incomplete window coverage")
        return np.empty((0, 0), dtype=np.float32)
    if text_length < 0 or values[0].ndim != 2:
        raise ValueError("window probability shape mismatch")

    column_count = values[0].shape[1]
    totals = np.zeros((text_length, column_count), dtype=np.float32)
    counts = np.zeros(text_length, dtype=np.int32)

    for window, value in zip(windows, values, strict=True):
        if window.start < 0 or window.end <= window.start or window.end > text_length:
            raise ValueError("invalid window coverage")
        if value.ndim != 2 or value.shape != (
            window.end - window.start,
            column_count,
        ):
            raise ValueError("window probability shape mismatch")
        totals[window.start : window.end] += value.astype(np.float32, copy=False)
        counts[window.start : window.end] += 1

    if np.any(counts == 0):
        raise ValueError("incomplete window coverage")

    totals /= counts[:, np.newaxis]
    return totals
