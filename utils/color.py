import numpy as np


def hex_to_rgb01(hex_color):
    h = str(hex_color).strip().lstrip("#")

    if len(h) == 3:
        h = "".join([c * 2 for c in h])

    if len(h) != 6:
        return np.array([1.0, 0.72, 0.64], dtype=np.float32)

    try:
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
        return np.array([r, g, b], dtype=np.float32)
    except ValueError:
        return np.array([1.0, 0.72, 0.64], dtype=np.float32)