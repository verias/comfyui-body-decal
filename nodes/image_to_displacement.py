import numpy as np
import torch
from PIL import Image, ImageFilter, ImageEnhance, ImageOps

from ..utils.image import (
    tensor_to_pil,
    pil_to_tensor,
    pil_mask_to_comfy_mask,
    resize_mask_array,
)


class ImageToDisplacementMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),

                "mode": (["luminance", "highpass", "soft_highpass", "edges"],),

                "blur": ("FLOAT", {
                    "default": 2.0,
                    "min": 0.0,
                    "max": 30.0,
                    "step": 0.1,
                }),

                "contrast": ("FLOAT", {
                    "default": 1.5,
                    "min": 0.1,
                    "max": 10.0,
                    "step": 0.1,
                }),

                "strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.05,
                }),

                "neutral_gray": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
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

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("displacement_map", "displacement_mask", "debug_image")
    FUNCTION = "make_displacement"
    CATEGORY = "image/mapping/body decal"

    def make_displacement(
        self,
        image,
        mode,
        blur,
        contrast,
        strength,
        neutral_gray,
        invert,
        debug,
        limit_mask=None,
    ):
        pil_img = tensor_to_pil(image).convert("RGB")
        W, H = pil_img.size

        gray = ImageOps.grayscale(pil_img)

        if mode == "luminance":
            disp = gray

            if blur > 0:
                disp = disp.filter(ImageFilter.GaussianBlur(radius=blur))

        elif mode == "highpass":
            soft = gray.filter(ImageFilter.GaussianBlur(radius=max(0.1, blur)))
            gray_arr = np.asarray(gray).astype(np.float32)
            soft_arr = np.asarray(soft).astype(np.float32)

            # Highpass centered around neutral gray.
            hp = gray_arr - soft_arr
            hp = hp * 2.0 + (neutral_gray * 255.0)

            disp = Image.fromarray(np.clip(hp, 0, 255).astype(np.uint8), "L")

        elif mode == "soft_highpass":
            gray_arr = np.asarray(gray).astype(np.float32)

            blur_radius = max(0.1, blur)
            large_blur = gray.filter(ImageFilter.GaussianBlur(radius=blur_radius))

            large_arr = np.asarray(large_blur).astype(np.float32)

            hp = gray_arr - large_arr

            hp *= 0.5

            hp += neutral_gray * 255.0

            disp = Image.fromarray(np.clip(hp, 0, 255).astype(np.uint8), "L")

        else:  # edges
            # PIL FIND_EDGES gives a usable lightweight edge map.
            disp = gray.filter(ImageFilter.FIND_EDGES)

            if blur > 0:
                disp = disp.filter(ImageFilter.GaussianBlur(radius=blur))

            # Put edges around neutral gray instead of pure black.
            edge_arr = np.asarray(disp).astype(np.float32)
            edge_arr = (edge_arr - 127.5) * strength + (neutral_gray * 255.0)
            disp = Image.fromarray(np.clip(edge_arr, 0, 255).astype(np.uint8), "L")

        disp_arr = np.asarray(disp).astype(np.float32) / 255.0

        # Auto-stretch before strength, so the displacement map uses more range.
        low = np.percentile(disp_arr, 2)
        high = np.percentile(disp_arr, 98)

        if high > low:
            disp_arr = (disp_arr - low) / (high - low)
            disp_arr = np.clip(disp_arr, 0.0, 1.0)

        # Recenter around neutral gray.
        disp_arr = neutral_gray + (disp_arr - 0.5) * contrast
        disp_arr = np.clip(disp_arr, 0.0, 1.0)

        # Strength pushes map away/toward neutral.
        disp_arr = neutral_gray + (disp_arr - neutral_gray) * strength
        disp_arr = np.clip(disp_arr, 0.0, 1.0)

        if invert:
            disp_arr = 1.0 - disp_arr

        if limit_mask is not None:
            lm = limit_mask[0].detach().cpu().numpy().astype(np.float32)

            if lm.shape != disp_arr.shape:
                lm = resize_mask_array(lm, W, H)

            # Outside mask becomes neutral gray, not black.
            disp_arr = disp_arr * lm + neutral_gray * (1.0 - lm)

        disp_img = Image.fromarray(np.clip(disp_arr * 255, 0, 255).astype(np.uint8), "L")

        # Mask output: non-neutral displacement strength.
        mask_arr = np.abs(disp_arr - neutral_gray) * 2.0
        mask_arr = np.clip(mask_arr, 0.0, 1.0)

        if limit_mask is not None:
            mask_arr *= lm

        mask_img = Image.fromarray(np.clip(mask_arr * 255, 0, 255).astype(np.uint8), "L")

        debug_img = disp_img.convert("RGB")

        if debug:
            # Make a simple visual preview: displacement map itself.
            debug_img = disp_img.convert("RGB")

        return (
            pil_to_tensor(disp_img.convert("RGB")),
            pil_mask_to_comfy_mask(mask_img),
            pil_to_tensor(debug_img),
        )