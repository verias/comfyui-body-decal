import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask, resize_mask_array
from ..utils.pose import get_people_from_pose, choose_largest_person
from ..utils.region import build_region_data, draw_region_mask, draw_region_debug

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

class BodyDecalRegion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),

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

                "placement_anchor": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01}),
                "placement_along_axis": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "placement_across_axis": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),

                "region_start_extend": ("FLOAT", {"default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01}),
                "region_end_extend": ("FLOAT", {"default": 0.35, "min": -1.0, "max": 2.0, "step": 0.01}),
                "region_inner_width": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
                "region_outer_width": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 1.5, "step": 0.01}),
                "region_feather": ("INT", {"default": 10, "min": 0, "max": 80, "step": 1}),

                "debug": ("BOOLEAN", {"default": True}),
            },
            "optional":  {
                "pose_keypoint": ("POSE_KEYPOINT",),                
                "user_region_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("IMAGE", "BODY_DECAL_REGION", "MASK", "IMAGE")
    RETURN_NAMES = (
        "image",
        "region_data",
        "region_mask",
        "debug_image"
        )
    FUNCTION = "create_region"
    CATEGORY = "image/postprocessing/body decal"

    def create_region(
        self,
        image,
        placement_region,
        placement_side,
        placement_anchor,
        placement_along_axis,
        placement_across_axis,
        region_start_extend,
        region_end_extend,
        region_inner_width,
        region_outer_width,
        region_feather,
        debug,
        pose_keypoint=None,        
        user_region_mask=None,
    ):
        base_pil = tensor_to_pil(image).convert("RGBA")
        W, H = base_pil.size

        if user_region_mask is not None:
            mask_arr = user_region_mask[0].detach().cpu().numpy().astype(np.float32)

            if mask_arr.shape != (H, W):
                mask_arr = resize_mask_array(mask_arr, W, H)

            region_data = build_region_data_from_mask(mask_arr, region_feather)

            if region_data is None:
                empty_mask = Image.new("L", (W, H), 0)
                return image, {}, pil_mask_to_comfy_mask(empty_mask), image

            mask_img = Image.fromarray(
                np.clip(mask_arr * 255, 0, 255).astype(np.uint8),
                "L",
            )

            if region_feather > 0:
                mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=region_feather))

            debug_img = base_pil
            if debug:
                debug_img = draw_region_debug(base_pil, region_data)

            return (
                image,
                region_data,
                pil_mask_to_comfy_mask(mask_img),
                pil_to_tensor(debug_img.convert("RGB")),
            )        

        people = get_people_from_pose(pose_keypoint)
        kpts = choose_largest_person(people)

        if kpts is None:
            empty_mask = Image.new("L", (W, H), 0)
            return image, {}, pil_mask_to_comfy_mask(empty_mask), image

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
            return image, {}, pil_mask_to_comfy_mask(empty_mask), image

        mask = draw_region_mask(region_data, W, H, region_feather)

        debug_img = base_pil
        if debug:
            debug_img = draw_region_debug(base_pil, region_data)

        return (
            image,
            region_data,
            pil_mask_to_comfy_mask(mask),
            pil_to_tensor(debug_img.convert("RGB")),
        )