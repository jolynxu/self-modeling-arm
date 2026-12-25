"""Find the red tip marker in a camera image."""

import numpy as np


def find_tip_pixel(image: np.ndarray, min_pixels: int = 5) -> np.ndarray | None:
    """Return the (column, row) centre of the red marker, or None if it is not visible."""
    # Widen first: uint8 arithmetic wraps around, so 10 - 20 would give 246.
    red, green, blue = np.moveaxis(image.astype(np.int16), -1, 0)
    mask = (red - green > 60) & (red - blue > 60)
    rows, columns = np.nonzero(mask)
    if len(rows) < min_pixels:
        return None
    return np.array([columns.mean(), rows.mean()])
