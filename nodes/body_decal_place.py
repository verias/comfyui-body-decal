import numpy as np
from PIL import Image, ImageOps

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask
from ..utils.alpha import apply_alpha_mode
from ..utils.warping import warp_rgba_to_quad


class BodyDecalPlace:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "decal": ("IMAGE",),
                "region_data": ("BODY_DECAL_REGION",),

                "decal_scale": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 3.0, "step": 0.01}),
                "decal_height": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.01}),
                "decal_width": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.01}),

                "decal_base_rotation": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0}),
                "decal_rotation_offset": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.5}),

                "warp_mode": (["rotate_paste", "perspective_quad"],),

                "manual_offset_x": ("FLOAT", {"default": 0.0, "min": -500.0, "max": 500.0, "step": 1.0}),
                "manual_offset_y": ("FLOAT", {"default": 0.0, "min": -500.0, "max": 500.0, "step": 1.0}),

                "alpha_mode": ([
                    "use_image_alpha",
                    "black_to_alpha",
                    "white_to_alpha",
                    "luma_to_alpha",
                    "none",
                ],),
                "alpha_threshold": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 1.0, "step": 0.01}),
                "alpha_softness": ("FLOAT", {"default": 0.10, "min": 0.001, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "decal_alpha_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("image", "decal_layer", "decal_mask")
    FUNCTION = "place_decal"
    CATEGORY = "image/postprocessing/body decal"

    def place_decal(
        self,
        image,
        decal,
        region_data,
        decal_scale,
        decal_height,
        decal_width,
        decal_base_rotation,
        decal_rotation_offset,
        warp_mode,
        manual_offset_x,
        manual_offset_y,
        alpha_mode,
        alpha_threshold,
        alpha_softness,
        decal_alpha_mask=None,
    ):
        base_pil = tensor_to_pil(image).convert("RGBA")
        decal_pil = tensor_to_pil(decal).convert("RGBA")
        W, H = base_pil.size

        if not region_data:
            empty = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            empty_mask = Image.new("L", (W, H), 0)
            return image, pil_to_tensor(empty.convert("RGB")), pil_mask_to_comfy_mask(empty_mask)

        dist = region_data["dist"]
        defaults = region_data["defaults"]
        angle = region_data["angle"] + defaults["base_rotation"] + decal_base_rotation + decal_rotation_offset
        anchor = region_data["anchor"]
        quad = region_data["quad"]

        original_dw, original_dh = decal_pil.size
        aspect = original_dw / max(original_dh, 1)

        target_h = int(dist * defaults["height"] * decal_height * decal_scale)
        target_w = int(target_h * aspect * defaults["width"] * decal_width)

        target_h = max(20, target_h)
        target_w = max(20, target_w)

        decal_rgba = decal_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)

        source_alpha = None

        if decal_alpha_mask is not None:
            source_alpha_arr = decal_alpha_mask[0].detach().cpu().numpy().astype(np.float32)

            source_alpha_arr = 1.0 - source_alpha_arr
            
            source_alpha_img = Image.fromarray(
                np.clip(source_alpha_arr * 255, 0, 255).astype(np.uint8),
                "L",
            )

            source_alpha_img = source_alpha_img.resize(
                (target_w, target_h),
                Image.Resampling.LANCZOS,
            )

            source_alpha = source_alpha_img
            
        decal_rgba = apply_alpha_mode(
            decal_rgba,
            alpha_mode=alpha_mode,
            threshold=alpha_threshold,
            softness=alpha_softness,
        )

        if alpha_mode == "use_image_alpha" and source_alpha is not None:
            decal_rgba.putalpha(source_alpha)

        # Preserve source PNG alpha when using image alpha mode.
        #if alpha_mode == "use_image_alpha":
         #   decal_rgba.putalpha(
          #      decal_rgba.getchannel("A")
           # )        

        if warp_mode == "perspective_quad":
            overlay_canvas = warp_rgba_to_quad(
                decal_rgba,
                (W, H),
                quad,
            )
        else:
            decal_rgba = decal_rgba.rotate(
                angle,
                expand=True,
                resample=Image.Resampling.BICUBIC,
            )

            rw, rh = decal_rgba.size

            paste_x = int(anchor[0] - rw * 0.50 + manual_offset_x)
            paste_y = int(anchor[1] - rh * 0.15 + manual_offset_y)

            overlay_canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            overlay_canvas.alpha_composite(decal_rgba, (paste_x, paste_y))

        overlay_arr = np.asarray(overlay_canvas).astype(np.float32) / 255.0
        alpha = overlay_arr[:, :, 3]

        return (
            image,
            pil_to_tensor(overlay_canvas.convert("RGB")),
            pil_mask_to_comfy_mask(Image.fromarray(np.clip(alpha * 255, 0, 255).astype(np.uint8), "L")),
        )