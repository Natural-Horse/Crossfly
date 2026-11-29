from __future__ import annotations

import numpy as np


def select_horizon_indices(horizon_len: int, horizon_points: int) -> list[int]:
    """Select evenly spaced action points; zero explicitly means all points."""
    if horizon_len <= 0:
        return []
    points = max(int(horizon_points), 0)
    if points == 0 or points >= horizon_len:
        return list(range(horizon_len))
    if points == 1:
        return [horizon_len - 1]
    values = np.linspace(0, horizon_len - 1, points + 1, dtype=np.float32)[1:]
    indices = [int(round(float(value))) for value in values]
    indices[-1] = horizon_len - 1
    deduped: list[int] = []
    for index in indices:
        index = min(max(index, 0), horizon_len - 1)
        if not deduped or deduped[-1] != index:
            deduped.append(index)
    return deduped
