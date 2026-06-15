import numpy as np
from PIL import Image

from .image import tensor_to_pil

def apply_displacement_to_rgba(image_rgba, displacement_map, strength_x, strength_y, neutral=0.5):
    """
    Warps an RGBA PIL image using a grayscale displacement map.
    displacement_map should be a Comfy IMAGE tensor.
    """
    if (
        displacement_map is None
        or (
            abs(strength_x) < 0.001
            and abs(strength_y) < 0.001
        )
    ):
        return image_rgba

    W, H = image_rgba.size

    disp_pil = tensor_to_pil(displacement_map).convert("L")
    if disp_pil.size != (W, H):
        disp_pil = disp_pil.resize((W, H), Image.Resampling.BILINEAR)

    img_arr = np.asarray(image_rgba).astype(np.float32)
    disp_arr = np.asarray(disp_pil).astype(np.float32) / 255.0

    # displacement centered around neutral gray
    offset = disp_arr - neutral

    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )

    # Reverse-map sampling:
    # output pixel samples from source coordinate shifted by displacement.
    src_x = xx - offset * strength_x
    src_y = yy - offset * strength_y

    src_x = np.clip(src_x, 0, W - 1)
    src_y = np.clip(src_y, 0, H - 1)

    x0 = np.floor(src_x).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y0 = np.floor(src_y).astype(np.int32)
    y1 = np.clip(y0 + 1, 0, H - 1)

    wx = src_x - x0
    wy = src_y - y0

    top = img_arr[y0, x0] * (1.0 - wx[..., None]) + img_arr[y0, x1] * wx[..., None]
    bottom = img_arr[y1, x0] * (1.0 - wx[..., None]) + img_arr[y1, x1] * wx[..., None]

    warped = top * (1.0 - wy[..., None]) + bottom * wy[..., None]

    return Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8), "RGBA")