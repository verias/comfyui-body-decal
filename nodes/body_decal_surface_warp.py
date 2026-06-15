import numpy as np
from PIL import Image

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask, resize_mask_array
from ..utils.displacement import apply_displacement_to_rgba

class BodyDecalSurfaceWarp:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "decal_layer": ("IMAGE",),
                "decal_mask": ("MASK",),

                "depth_strength_x": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.5}),
                "depth_strength_y": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.5}),
                "depth_neutral": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),

                "displace_strength_x": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.5}),
                "displace_strength_y": ("FLOAT", {"default": 8.0, "min": -100.0, "max": 100.0, "step": 0.5}),
                "displace_neutral": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "depth_map": ("IMAGE",),
                "displacement_map": ("IMAGE",),
                "region_mask": ("MASK",),
                "clip_mask": ("MASK",),                
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("warped_decal_layer", "warped_decal_mask")
    FUNCTION = "warp_surface"
    CATEGORY = "image/postprocessing/body decal"

    def warp_surface(
        self,
        decal_layer,
        decal_mask,
        depth_strength_x,
        depth_strength_y,
        depth_neutral,
        displace_strength_x,
        displace_strength_y,
        displace_neutral,
        depth_map=None,
        displacement_map=None,
        region_mask=None,
        clip_mask=None,
    ):
        layer_rgb = tensor_to_pil(decal_layer).convert("RGBA")
        W, H = layer_rgb.size

        mask_arr = decal_mask[0].detach().cpu().numpy().astype(np.float32)

        if mask_arr.shape != (H, W):
            mask_img = Image.fromarray(np.clip(mask_arr * 255, 0, 255).astype(np.uint8), "L")
            mask_img = mask_img.resize((W, H), Image.Resampling.BILINEAR)
            mask_arr = np.asarray(mask_img).astype(np.float32) / 255.0

        arr = np.asarray(layer_rgb).astype(np.float32)
        if region_mask is not None:
            rm = region_mask[0].detach().cpu().numpy().astype(np.float32)
            if rm.shape != (H, W):
                rm = resize_mask_array(rm, W, H)
            mask_arr *= rm

        if clip_mask is not None:
            cm = clip_mask[0].detach().cpu().numpy().astype(np.float32)
            if cm.shape != (H, W):
                cm = resize_mask_array(cm, W, H)
            mask_arr *= cm        
        arr[:, :, 3] = mask_arr * 255.0
        layer_rgba = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

        layer_rgba = apply_displacement_to_rgba(
            layer_rgba,
            depth_map,
            depth_strength_x,
            depth_strength_y,
            depth_neutral,
        )

        layer_rgba = apply_displacement_to_rgba(
            layer_rgba,
            displacement_map,
            displace_strength_x,
            displace_strength_y,
            displace_neutral,
        )

        warped_arr = np.asarray(layer_rgba).astype(np.float32) / 255.0
        warped_alpha = warped_arr[:, :, 3]

        return (
            pil_to_tensor(layer_rgba.convert("RGB")),
            pil_mask_to_comfy_mask(Image.fromarray(np.clip(warped_alpha * 255, 0, 255).astype(np.uint8), "L")),
        )