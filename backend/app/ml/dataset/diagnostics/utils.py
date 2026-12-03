from typing import Any

import numpy as np


def to_python(value: Any) -> Any:
    """Converts numpy scalars to plain Python so evidence is JSON-safe."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def percentage(part: float, whole: float) -> float:
    """part / whole as a percentage rounded to 2 decimals; 0.0 if whole is 0."""
    if not whole:
        return 0.0
    return round(float(part) * 100.0 / float(whole), 2)


def ratio(part: float, whole: float, digits: int = 4) -> float:
    """part / whole rounded to `digits` decimals; 0.0 if whole is 0."""
    if not whole:
        return 0.0
    return round(float(part) / float(whole), digits)


def round4(value: Any) -> float:
    """float(value) rounded to 4 decimals (for statistics in evidence)."""
    return round(float(value), 4)


def safe_str(value: Any, max_length: int = 100) -> str:
    """String form of a cell value, truncated so evidence stays small."""
    text = str(to_python(value))
    if len(text) > max_length:
        return text[: max_length - 3] + "..."
    return text


def describe_columns(columns: list[str], limit: int = 5) -> str:
    """'a, b, c' or 'a, b, c, d, e and 7 more' for use in messages."""
    shown = ", ".join(str(c) for c in columns[:limit])
    remaining = len(columns) - limit
    return f"{shown} and {remaining} more" if remaining > 0 else shown


def class_label(value: Any, max_length: int = 100) -> str:
    """
    Stable string label for a target class. Whole-number floats render
    as "1", not "1.0" (an integer target containing NaN loads as float).
    """
    value = to_python(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return safe_str(value, max_length)