import numpy as np
from PIL import Image


def find_perspective_coeffs(src_pts, dst_pts):
    matrix = []

    for src, dst in zip(src_pts, dst_pts):
        x, y = src
        u, v = dst

        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])

    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(dst_pts, dtype=np.float64).reshape(8)

    coeffs = np.linalg.solve(a, b)
    return coeffs.tolist()


def warp_rgba_to_quad(decal_rgba, canvas_size, quad):
    """
    Warps decal_rgba into quad on a transparent canvas.

    quad order:
      p1 top-left
      p2 top-right
      p3 bottom-right
      p4 bottom-left
    """
    W, H = canvas_size
    dw, dh = decal_rgba.size

    src = [
        (0, 0),
        (dw, 0),
        (dw, dh),
        (0, dh),
    ]

    dst = [(float(p[0]), float(p[1])) for p in quad]

    coeffs = find_perspective_coeffs(dst, src)

    warped = decal_rgba.transform(
        (W, H),
        Image.Transform.PERSPECTIVE,
        coeffs,
        Image.Resampling.BICUBIC,
    )

    return warped