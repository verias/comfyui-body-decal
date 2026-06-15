import colorsys
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask, resize_mask_array
from ..utils.color import hex_to_rgb01

class ColorRangeMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_color": ("STRING", {
                    "default": "#f0b6a5",
                }),

                "hue_tolerance": ("FLOAT", {
                    "default": 0.06,
                    "min": 0.0,
                    "max": 0.5,
                    "step": 0.005,
                }),
                "sat_tolerance": ("FLOAT", {
                    "default": 0.35,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "val_tolerance": ("FLOAT", {
                    "default": 0.45,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),

                "feather": ("INT", {
                    "default": 6,
                    "min": 0,
                    "max": 80,
                    "step": 1,
                }),
                "invert": ("BOOLEAN", {
                    "default": False,
                }),
                "debug": ("BOOLEAN", {
                    "default": True,
                }),
            },
            "optional": {
                "limit_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("mask", "debug_image")
    FUNCTION = "make_mask"
    CATEGORY = "image/masking/body decal"

    def make_mask(
        self,
        image,
        target_color,
        hue_tolerance,
        sat_tolerance,
        val_tolerance,
        feather,
        invert,
        debug,
        limit_mask=None,
    ):
        pil_img = tensor_to_pil(image).convert("RGB")
        W, H = pil_img.size

        arr = np.asarray(pil_img).astype(np.float32) / 255.0

        sample_rgb = hex_to_rgb01(target_color)
        sample_hsv = colorsys.rgb_to_hsv(
            float(sample_rgb[0]),
            float(sample_rgb[1]),
            float(sample_rgb[2]),
        )

        flat = arr.reshape((-1, 3))

        hsv = np.array([
            colorsys.rgb_to_hsv(float(r), float(g), float(b))
            for r, g, b in flat
        ], dtype=np.float32).reshape((H, W, 3))

        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        sh, ss, sv = sample_hsv

        hue_diff = np.abs(h - sh)
        hue_diff = np.minimum(hue_diff, 1.0 - hue_diff)

        mask_arr = (
            (hue_diff <= hue_tolerance) &
            (np.abs(s - ss) <= sat_tolerance) &
            (np.abs(v - sv) <= val_tolerance)
        ).astype(np.float32)

        if limit_mask is not None:
            lm = limit_mask[0].detach().cpu().numpy().astype(np.float32)

            if lm.shape != mask_arr.shape:
                lm = resize_mask_array(lm, W, H)

            mask_arr *= lm

        if invert:
            mask_arr = 1.0 - mask_arr

        mask_img = Image.fromarray(np.clip(mask_arr * 255, 0, 255).astype(np.uint8), "L")

        if feather > 0:
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=feather))

        debug_img = pil_img.convert("RGBA")

        if debug:
            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            mask_vis = np.asarray(mask_img).astype(np.float32) / 255.0
            overlay_arr = np.zeros((H, W, 4), dtype=np.uint8)
            overlay_arr[:, :, 0] = 0
            overlay_arr[:, :, 1] = 255
            overlay_arr[:, :, 2] = 255
            overlay_arr[:, :, 3] = np.clip(mask_vis * 120, 0, 255).astype(np.uint8)
            overlay = Image.fromarray(overlay_arr, "RGBA")
            debug_img.alpha_composite(overlay)

        return (
            pil_mask_to_comfy_mask(mask_img),
            pil_to_tensor(debug_img.convert("RGB")),
        )
