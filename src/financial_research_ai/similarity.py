"""Vector comparison using the Python standard library."""

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine of the angle between two nonzero vectors."""
    if len(a) != len(b):
        raise ValueError("Vector dimensions differ.")
    denominator = math.hypot(*a) * math.hypot(*b)
    if not denominator or not math.isfinite(denominator):
        raise ValueError("Expected finite, nonzero vectors.")
    return max(-1.0, min(1.0, math.sumprod(a, b) / denominator))
