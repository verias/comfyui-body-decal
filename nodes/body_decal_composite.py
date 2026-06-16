import numpy as np
from PIL import Image

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask, resize_mask_array
from ..utils.blend import (
    screen_blend,
    add_blend,
    normal_blend,
    multiply_blend,
    overlay_blend,
)


class BodyDecalComposite:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "decal_layer": ("IMAGE",),
                "decal_mask": ("MASK",),

                "blend_mode": (["normal", "screen", "add", "multiply", "overlay"],),
                "opacity": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "clip_mask": ("MASK",),
                "composite_preset": ("BODY_DECAL_COMPOSITE_PRESET",),                
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "composite"
    CATEGORY = "image/postprocessing/body decal"

    def composite(
        self,
        image,
        decal_layer,
        decal_mask,
        blend_mode,
        opacity,
        clip_mask=None,
        composite_preset=None,
    ):
        base_pil = tensor_to_pil(image).convert("RGB")
        layer_pil = tensor_to_pil(decal_layer).convert("RGB")
        W, H = base_pil.size

        base_arr = np.asarray(base_pil).astype(np.float32) / 255.0
        overlay_rgb = np.asarray(layer_pil).astype(np.float32) / 255.0

        decal_mask_arr = decal_mask[0].detach().cpu().numpy().astype(np.float32)

        if decal_mask_arr.shape != (H, W):
            decal_mask_arr = resize_mask_array(decal_mask_arr, W, H)

        final_mask = decal_mask_arr

        if clip_mask is not None:
            cm = clip_mask[0].detach().cpu().numpy().astype(np.float32)
            if cm.shape != (H, W):
                cm = resize_mask_array(cm, W, H)
            final_mask *= cm

        if composite_preset is not None:
            blend_mode = composite_preset.get("blend_mode", blend_mode)
            opacity = composite_preset.get("opacity", opacity)   

        overlay_rgba = tensor_to_pil(decal_layer).convert("RGBA")

        overlay_rgb = np.asarray(
            overlay_rgba.convert("RGB")
        ).astype(np.float32) / 255.0

        overlay_alpha = (
            np.asarray(overlay_rgba)[:, :, 3]
            .astype(np.float32)
            / 255.0
        )

        final_mask *= overlay_alpha
        
        final_mask = np.clip(final_mask * opacity, 0.0, 1.0)
        alpha_3 = final_mask[:, :, None]

        if blend_mode == "screen":
            result = screen_blend(base_arr, overlay_rgb, alpha_3)
        elif blend_mode == "add":
            result = add_blend(base_arr, overlay_rgb, alpha_3)
        elif blend_mode == "multiply":
            result = multiply_blend(base_arr, overlay_rgb, alpha_3)
        elif blend_mode == "overlay":
            result = overlay_blend(base_arr, overlay_rgb, alpha_3)
        else:
            result = normal_blend(base_arr, overlay_rgb, alpha_3)

        result_img = Image.fromarray(np.clip(result * 255, 0, 255).astype(np.uint8), "RGB")
        mask_img = Image.fromarray(np.clip(final_mask * 255, 0, 255).astype(np.uint8), "L")

        return (
            pil_to_tensor(result_img),
            pil_mask_to_comfy_mask(mask_img),
        )