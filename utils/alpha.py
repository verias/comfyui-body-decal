import numpy as np
from PIL import Image


def apply_alpha_mode(
    image_rgba,
    alpha_mode="use_image_alpha",
    threshold=0.03,
    softness=0.10,
):
    arr = np.asarray(image_rgba).astype(np.float32) / 255.0

    rgb = arr[:, :, :3]
    existing_alpha = arr[:, :, 3]

    brightness = rgb.max(axis=2)

    if alpha_mode == "none":
        alpha = np.ones_like(existing_alpha)

    elif alpha_mode == "use_image_alpha":
        alpha = existing_alpha

    elif alpha_mode == "black_to_alpha":
        # black becomes transparent, brighter pixels become opaque
        alpha = np.clip((brightness - threshold) / max(softness, 1e-6), 0.0, 1.0)
        alpha = np.minimum(alpha, existing_alpha)

    elif alpha_mode == "white_to_alpha":
        # white becomes transparent, darker pixels become opaque
        alpha = np.clip(((1.0 - brightness) - threshold) / max(softness, 1e-6), 0.0, 1.0)
        alpha = np.minimum(alpha, existing_alpha)

    elif alpha_mode == "luma_to_alpha":
        # brightness directly drives alpha
        alpha = np.clip(brightness, 0.0, 1.0)
        alpha = np.minimum(alpha, existing_alpha)

    else:
        alpha = existing_alpha

    arr[:, :, 3] = alpha

    return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), "RGBA")