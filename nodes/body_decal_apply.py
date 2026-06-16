import math
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageDraw, ImageOps

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask, resize_mask_array
from ..utils.pose import (
    get_people_from_pose,
    choose_largest_person,
)
from ..utils.blend import (
    screen_blend,
    add_blend,
    normal_blend,
    multiply_blend,
    overlay_blend,
)

from ..utils.displacement import apply_displacement_to_rgba
from ..utils.alpha import apply_alpha_mode
from ..utils.warping import warp_rgba_to_quad
from ..utils.region import ( 
    build_region_data,
    draw_region_mask,
    draw_region_debug
)

def build_region_data_from_mask(mask_arr, feather=0):
    ys, xs = np.where(mask_arr > 0.05)

    if len(xs) < 10 or len(ys) < 10:
        return None

    x1 = float(xs.min())
    x2 = float(xs.max())
    y1 = float(ys.min())
    y2 = float(ys.max())

    cx = (x1 + x2) / 2.0

    point_a = np.array([cx, y1], dtype=np.float32)
    point_b = np.array([cx, y2], dtype=np.float32)
    point_c = np.array([x2, (y1 + y2) / 2.0], dtype=np.float32)

    axis = point_b - point_a
    axis_len = float(np.linalg.norm(axis))

    if axis_len < 10:
        return None

    axis_unit = axis / axis_len
    perp = np.array([-axis_unit[1], axis_unit[0]], dtype=np.float32)

    dist = axis_len
    angle = 90.0
    anchor = (point_a + point_b) / 2.0

    p1 = np.array([x1, y1], dtype=np.float32)
    p2 = np.array([x2, y1], dtype=np.float32)
    p3 = np.array([x2, y2], dtype=np.float32)
    p4 = np.array([x1, y2], dtype=np.float32)

    return {
        "placement_region": "user_mask",
        "placement_side": "manual",
        "point_a": point_a,
        "point_b": point_b,
        "point_c": point_c,
        "axis": axis,
        "axis_unit": axis_unit,
        "perp": perp,
        "dist": dist,
        "angle": angle,
        "anchor": anchor,
        "quad": [p1, p2, p3, p4],
        "defaults": {
            "base_rotation": 0.0,
            "height": 1.0,
            "width": 1.0,
        },
    }

class BodyDecalApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "decal": ("IMAGE",),
                "section_placement": ("STRING", {"default": "— Placement / Body Region —"}),
                "placement_region": ([
                    "nose",
                    "neck_side",
                    "upper_arm",
                    "forearm",
                    "thigh",
                    "lower_leg",
                    "torso_side",
                    "torso_front",
                ],),
                "placement_side": (["viewer_left", "viewer_right"],),
                "placement_anchor": ("FLOAT", {
                    "default": 0.20,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "placement_along_axis": ("FLOAT", {
                    "default": 0.0,
                    "min": -2.0,
                    "max": 2.0,
                    "step": 0.01,
                }),
                "placement_across_axis": ("FLOAT", {
                    "default": 0.0,
                    "min": -2.0,
                    "max": 2.0,
                    "step": 0.01,
                }),

                "section_region": ("STRING", {"default": "— Region Mask —"}),                
                "region_start_extend": ("FLOAT", {
                    "default": 0.00,
                    "min": -1.00,
                    "max": 1.00,
                    "step": 0.01,
                }),
                "region_end_extend": ("FLOAT", {
                    "default": 0.35,
                    "min": -1.00,
                    "max": 2.00,
                    "step": 0.01,
                }),                
                "region_inner_width": ("FLOAT", {
                    "default": 0.10,
                    "min": 0.00,
                    "max": 1.00,
                    "step": 0.01,
                }),
                "region_outer_width": ("FLOAT", {
                    "default": 0.22,
                    "min": 0.00,
                    "max": 1.50,
                    "step": 0.01,
                }),                
                "region_feather": ("INT", {
                    "default": 10,
                    "min": 0,
                    "max": 80,
                    "step": 1,
                }),

                "section_decal": ("STRING", {"default": "— Decal Size / Rotation —"}), 
                "decal_scale": ("FLOAT", {
                    "default": 1.00,
                    "min": 0.20,
                    "max": 3.00,
                    "step": 0.01,
                }),
                "decal_height": ("FLOAT", {
                    "default": 1.05,
                    "min": 0.20,
                    "max": 4.00,
                    "step": 0.01,
                }),
                "decal_width": ("FLOAT", {
                    "default": 1.00,
                    "min": 0.20,
                    "max": 4.00,
                    "step": 0.01,
                }),                               
                "decal_base_rotation": ("FLOAT", {
                    "default": 0.0,
                    "min": -180.0,
                    "max": 180.0,
                    "step": 1.0,
                }),                
                "decal_rotation_offset": ("FLOAT", {
                    "default": 0.00,
                    "min": -90.0,
                    "max": 90.0,
                    "step": 0.5,
                }),
                "manual_offset_x": ("FLOAT", {
                    "default": 0.00,
                    "min": -500.0,
                    "max": 500.0,
                    "step": 1.0,
                }),
                "manual_offset_y": ("FLOAT", {
                    "default": 0.00,
                    "min": -500.0,
                    "max": 500.0,
                    "step": 1.0,
                }),                
                "warp_mode": (["rotate_paste", "perspective_quad"],),

                "section_alpha": ("STRING", {"default": "— Alpha / Blend —"}),  
                "blend_mode": (["screen", "add", "normal", "multiply", "overlay"],),                
                "opacity": ("FLOAT", {
                    "default": 0.75,
                    "min": 0.00,
                    "max": 1.00,
                    "step": 0.01,
                }),                              
                "alpha_mode": ([
                    "use_image_alpha",
                    "black_to_alpha",
                    "white_to_alpha",
                    "luma_to_alpha",
                    "none",
                ],),       
                "alpha_threshold": ("FLOAT", {
                    "default": 0.03,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "alpha_softness": ("FLOAT", {
                    "default": 0.10,
                    "min": 0.001,
                    "max": 1.0,
                    "step": 0.01,
                }),            

                "section_displacement": ("STRING", {"default": "— Displacement Warp —"}),                
                "displace_strength_x": ("FLOAT", {
                    "default": 0.0,
                    "min": -100.0,
                    "max": 100.0,
                    "step": 0.5,
                }),
                "displace_strength_y": ("FLOAT", {
                    "default": 8.0,
                    "min": -100.0,
                    "max": 100.0,
                    "step": 0.5,
                }),
                "displace_neutral": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "depth_strength_x": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.5}),
                "depth_strength_y": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.5}),
                "depth_neutral": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),                              

                "section_debug": ("STRING", {"default": "— Debug —"}),                             
                "debug": ("BOOLEAN", {
                    "default": True,
                }),
            },
            "optional": {
                "pose_keypoint": ("POSE_KEYPOINT",),  
                "user_region_mask": ("MASK",),              
                "clip_mask": ("MASK",),
                "depth_map":  ("IMAGE",),
                "displacement_map": ("IMAGE",),
                "decal_alpha_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "mask", "debug_image")
    FUNCTION = "apply_decal"
    CATEGORY = "image/postprocessing/body decal"

    def apply_decal(
        self,
        image,
        decal,
        section_placement,
        placement_region,
        placement_side,
        placement_anchor,
        placement_along_axis,
        placement_across_axis,
        manual_offset_x,
        manual_offset_y,

        section_region,
        region_start_extend,
        region_end_extend,
        region_inner_width,
        region_outer_width,  
        region_feather,

        section_decal,
        decal_scale,
        decal_height,
        decal_width,
        warp_mode,
        decal_base_rotation,
        decal_rotation_offset,


        section_alpha,
        blend_mode,
        opacity,        
        alpha_mode,
        alpha_threshold,
        alpha_softness,

        section_displacement,
        depth_strength_x,
        depth_strength_y,
        depth_neutral,
        displace_strength_x,
        displace_strength_y,
        displace_neutral,        

        section_debug,
        debug,
        pose_keypoint=None,
        user_region_mask=None,       
        clip_mask=None,
        displacement_map=None,
        depth_map=None,
        decal_alpha_mask=None,
    ):
        base_pil = tensor_to_pil(image).convert("RGBA")
        decal_pil = tensor_to_pil(decal).convert("RGBA")

        W, H = base_pil.size

        if user_region_mask is not None:
            mask_arr = user_region_mask[0].detach().cpu().numpy().astype(np.float32)

            if mask_arr.shape != (H, W):
                mask_arr = resize_mask_array(mask_arr, W, H)

            region_data = build_region_data_from_mask(mask_arr, region_feather)

            if region_data is None:
                empty_mask = Image.new("L", (W, H), 0)
                return image, pil_mask_to_comfy_mask(empty_mask), image

            mask = Image.fromarray(
                np.clip(mask_arr * 255, 0, 255).astype(np.uint8),
                "L",
            )

            if region_feather > 0:
                mask = mask.filter(ImageFilter.GaussianBlur(radius=region_feather))

            debug_img = base_pil
            if debug:
                debug_img = draw_region_debug(base_pil, region_data)
                
        else:
            people = get_people_from_pose(pose_keypoint)
            kpts = choose_largest_person(people)

            if kpts is None:
                empty_mask = Image.new("L", (W, H), 0)
                return image, pil_mask_to_comfy_mask(empty_mask), image

            region_data = build_region_data(
                kpts,
                placement_region,
                placement_side,
                placement_anchor,
                placement_along_axis,
                placement_across_axis,
                region_start_extend,
                region_end_extend,
                region_inner_width,
                region_outer_width,
            )

            if region_data is None:
                empty_mask = Image.new("L", (W, H), 0)
                return image, pil_mask_to_comfy_mask(empty_mask), image

            mask = draw_region_mask(region_data, W, H, region_feather) 
        
        point_a = region_data["point_a"]
        point_b = region_data["point_b"]
        point_c = region_data["point_c"]
        dist = region_data["dist"]
        angle = region_data["angle"]
        anchor = region_data["anchor"]
        polygon = [tuple(p) for p in region_data["quad"]]
        region_defaults = region_data["defaults"]

        quad = region_data["quad"]

        angle += region_defaults["base_rotation"] + decal_base_rotation + decal_rotation_offset

        original_dw, original_dh = decal_pil.size
        aspect = original_dw / max(original_dh, 1)

        target_h = int(dist * region_defaults["height"] * decal_height * decal_scale)
        target_w = int(target_h * aspect * region_defaults["width"] * decal_width)

        target_h = max(20, target_h)
        target_w = max(20, target_w)

        # Prepare decal alpha.
        decal_rgba = decal_pil.resize(
            (target_w, target_h),
            Image.Resampling.LANCZOS,
        )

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
       
        if user_region_mask is None:
            mask = Image.new("L", (W, H), 0)
            draw = ImageDraw.Draw(mask)
            draw.polygon(polygon, fill=255)

            if region_feather > 0:
                mask = mask.filter(ImageFilter.GaussianBlur(radius=region_feather))

        # Combine overlay alpha with placement mask.
        overlay_arr = np.asarray(overlay_canvas).astype(np.float32) / 255.0
        base_arr = np.asarray(base_pil.convert("RGB")).astype(np.float32) / 255.0
        mask_arr = np.asarray(mask).astype(np.float32) / 255.0

        if clip_mask is not None:
            cm = clip_mask[0].detach().cpu().numpy().astype(np.float32)

            if cm.shape != mask_arr.shape:
                cm = resize_mask_array(cm, W, H)

            mask_arr *= cm

        # Bake the region/clip mask into the decal alpha first.
        overlay_arr[:, :, 3] *= mask_arr * opacity

        overlay_canvas = Image.fromarray(
            np.clip(overlay_arr * 255, 0, 255).astype(np.uint8),
            "RGBA",
        )

        # Apply depth map
        overlay_canvas = apply_displacement_to_rgba(
            overlay_canvas,
            depth_map,
            depth_strength_x,
            depth_strength_y,
            depth_neutral,
        )
        # Now displace the already-masked decal layer.
        overlay_canvas = apply_displacement_to_rgba(
            overlay_canvas,
            displacement_map,
            displace_strength_x,
            displace_strength_y,
            displace_neutral,
        )

        # Re-read displaced overlay for final blend.
        overlay_arr = np.asarray(overlay_canvas).astype(np.float32) / 255.0
        overlay_rgb = overlay_arr[:, :, :3]
        overlay_alpha = overlay_arr[:, :, 3]
        overlay_alpha_3 = overlay_alpha[:, :, None]

        if blend_mode == "screen":
            result = screen_blend(base_arr, overlay_rgb, overlay_alpha_3)
        elif blend_mode == "add":
            result = add_blend(base_arr, overlay_rgb, overlay_alpha_3)
        elif blend_mode == "multiply":
            result = multiply_blend(base_arr, overlay_rgb, overlay_alpha_3)
        elif blend_mode == "overlay":
            result = overlay_blend(base_arr, overlay_rgb, overlay_alpha_3)
        else:
            result = normal_blend(base_arr, overlay_rgb, overlay_alpha_3)

        result_img = Image.fromarray(np.clip(result * 255, 0, 255).astype(np.uint8))

        # Debug preview.
        debug_img = result_img.convert("RGBA")
        if debug:
            dbg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dbg_draw = ImageDraw.Draw(dbg)
            dbg_draw.line([tuple(point_a), tuple(point_b)], fill=(255, 0, 0, 255), width=3)
            dbg_draw.ellipse((point_a[0]-5, point_a[1]-5, point_a[0]+5, point_a[1]+5), fill=(0, 128, 255, 255))
            dbg_draw.ellipse((point_b[0]-5, point_b[1]-5, point_b[0]+5, point_b[1]+5), fill=(0, 255, 0, 255))

            if point_c is not None:
                dbg_draw.ellipse((point_c[0]-5, point_c[1]-5, point_c[0]+5, point_c[1]+5), fill=(255, 255, 0, 255))

            dbg_draw.polygon(polygon, outline=(255, 0, 255, 255))

            debug_img.alpha_composite(dbg)

        return (
            pil_to_tensor(result_img.convert("RGB")),
            torch.from_numpy(overlay_alpha.astype(np.float32))[None,],
            pil_to_tensor(debug_img.convert("RGB")),
        )
