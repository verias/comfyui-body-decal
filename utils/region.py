import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..utils.pose import (
    NOSE,
    NECK,
    R_SHOULDER,
    L_SHOULDER,
    R_ELBOW,
    L_ELBOW,
    R_WRIST,
    L_WRIST,
    R_HIP,
    L_HIP,
    R_KNEE,
    L_KNEE,
    R_ANKLE,
    L_ANKLE,
    R_EAR,
    L_EAR,
    valid_point,
)

def resolve_region_points(kpts, placement, side):
    """
    Returns point_a, point_b, point_c.

    point_a → point_b defines the main body-part axis.
    point_c is optional support geometry for scale/width.
    """

    if side == "viewer_left":
        SHOULDER = R_SHOULDER
        ELBOW = R_ELBOW
        WRIST = R_WRIST
        HIP = R_HIP
        KNEE = R_KNEE
        ANKLE = R_ANKLE
        EAR = R_EAR
    else:
        SHOULDER = L_SHOULDER
        ELBOW = L_ELBOW
        WRIST = L_WRIST
        HIP = L_HIP
        KNEE = L_KNEE
        ANKLE = L_ANKLE
        EAR = L_EAR

    if placement == "nose":
        nose = valid_point(kpts, NOSE)

        if nose is None:
            return None, None, None

        neck = valid_point(kpts, NECK)

        if neck is not None:
            axis = neck - nose
            axis_len = np.linalg.norm(axis)

            if axis_len > 1:
                axis = axis / axis_len

                point_a = nose - axis * 12.0
                point_b = nose + axis * 12.0
            else:
                point_a = nose + np.array([0.0, -12.0], dtype=np.float32)
                point_b = nose + np.array([0.0, 12.0], dtype=np.float32)

        else:
            point_a = nose + np.array([0.0, -12.0], dtype=np.float32)
            point_b = nose + np.array([0.0, 12.0], dtype=np.float32)

        point_c = nose + np.array([12.0, 0.0], dtype=np.float32)

        return point_a, point_b, point_c

    if placement == "neck_side":
        point_a = valid_point(kpts, EAR)
        point_b = valid_point(kpts, NECK)
        point_c = valid_point(kpts, SHOULDER)

        if point_a is None and point_b is not None and point_c is not None:
            direction = point_c - point_b
            point_a = point_b - direction * 0.85
            point_a[0] = point_b[0] + (point_c[0] - point_b[0]) * 0.35

        return point_a, point_b, point_c

    if placement == "upper_arm":
        return (
            valid_point(kpts, SHOULDER),
            valid_point(kpts, ELBOW),
            valid_point(kpts, WRIST),
        )

    if placement == "forearm":
        return (
            valid_point(kpts, ELBOW),
            valid_point(kpts, WRIST),
            valid_point(kpts, SHOULDER),
        )

    if placement == "thigh":
        return (
            valid_point(kpts, HIP),
            valid_point(kpts, KNEE),
            valid_point(kpts, ANKLE),
        )

    if placement == "lower_leg":
        return (
            valid_point(kpts, KNEE),
            valid_point(kpts, ANKLE),
            valid_point(kpts, HIP),
        )

    if placement == "torso_side":
        return (
            valid_point(kpts, SHOULDER),
            valid_point(kpts, HIP),
            valid_point(kpts, NECK),
        )
        
    if placement == "torso_front":
        l_shoulder = valid_point(kpts, L_SHOULDER)
        r_shoulder = valid_point(kpts, R_SHOULDER)
        l_hip = valid_point(kpts, L_HIP)
        r_hip = valid_point(kpts, R_HIP)

        if l_shoulder is None or r_shoulder is None or l_hip is None or r_hip is None:
            return None, None, None

        shoulder_mid = (l_shoulder + r_shoulder) / 2.0
        hip_mid = (l_hip + r_hip) / 2.0

        if side == "viewer_left":
            support = r_shoulder
        else:
            support = l_shoulder

        return shoulder_mid, hip_mid, support    

    return None, None, None

def get_region_defaults(placement):

    defaults = {
        "nose": {
            "base_rotation": 0.0,
            "height": 0.40,
            "width": 0.40,
        },        
        "neck_side": {
            "base_rotation": -90.0,
            "height": 1.00,
            "width": 1.00,
        },

        "upper_arm": {
            "base_rotation": 0.0,
            "height": 0.85,
            "width": 0.65,
        },

        "forearm": {
            "base_rotation": 0.0,
            "height": 0.90,
            "width": 0.55,
        },

        "thigh": {
            "base_rotation": 0.0,
            "height": 1.10,
            "width": 0.75,
        },

        "lower_leg": {
            "base_rotation": 0.0,
            "height": 0.90,
            "width": 0.55,
        },

        "torso_side": {
            "base_rotation": 0.0,
            "height": 1.10,
            "width": 0.85,
        },

        "torso_front": {
            "base_rotation": 0.0,
            "height": 1.25,
            "width": 1.25,
        },
    }

    return defaults.get(
        placement,
        {
            "base_rotation": 0.0,
            "height": 1.0,
            "width": 1.0,
        }
    )

def build_region_data(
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
):
    point_a, point_b, point_c = resolve_region_points(
        kpts,
        placement_region,
        placement_side,
    )

    if point_a is None or point_b is None:
        return None

    axis = point_b - point_a
    axis_len = float(np.linalg.norm(axis))

    if axis_len < 10:
        return None

    axis_unit = axis / axis_len
    dist = axis_len

    defaults = get_region_defaults(placement_region)

    angle = math.degrees(math.atan2(axis[1], axis[0]))

    perp = np.array([-axis_unit[1], axis_unit[0]], dtype=np.float32)

    if point_c is not None:
        toward_support = point_c - point_b
        if np.dot(perp, toward_support) < 0:
            perp = -perp

    anchor = point_a * (1.0 - placement_anchor) + point_b * placement_anchor
    anchor = anchor + axis_unit * (dist * placement_along_axis)
    anchor = anchor + perp * (dist * placement_across_axis)

    width_inner = dist * region_inner_width
    width_outer = dist * region_outer_width

    region_top = point_a + axis_unit * (dist * placement_along_axis)
    region_bottom = point_b + axis_unit * (dist * placement_along_axis)

    region_top = region_top - axis_unit * (dist * region_start_extend)
    region_bottom = region_bottom + axis_unit * (dist * region_end_extend)

    region_top = region_top + perp * (dist * placement_across_axis)
    region_bottom = region_bottom + perp * (dist * placement_across_axis)

    p1 = region_top - perp * width_inner
    p2 = region_top + perp * width_outer
    p3 = region_bottom + perp * width_outer
    p4 = region_bottom - perp * width_inner

    return {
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
        "defaults": defaults,
    }

def draw_region_mask(region_data, width, height, feather=0):
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    polygon = [tuple(p) for p in region_data["quad"]]
    draw.polygon(polygon, fill=255)

    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))

    return mask


def draw_region_debug(base_rgba, region_data):
    debug_img = base_rgba.copy()
    dbg = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(dbg)

    point_a = region_data["point_a"]
    point_b = region_data["point_b"]
    point_c = region_data["point_c"]
    polygon = [tuple(p) for p in region_data["quad"]]

    draw.line([tuple(point_a), tuple(point_b)], fill=(255, 0, 0, 255), width=3)
    draw.ellipse((point_a[0]-5, point_a[1]-5, point_a[0]+5, point_a[1]+5), fill=(0, 128, 255, 255))
    draw.ellipse((point_b[0]-5, point_b[1]-5, point_b[0]+5, point_b[1]+5), fill=(0, 255, 0, 255))

    if point_c is not None:
        draw.ellipse((point_c[0]-5, point_c[1]-5, point_c[0]+5, point_c[1]+5), fill=(255, 255, 0, 255))

    draw.polygon(polygon, outline=(255, 0, 255, 255))
    debug_img.alpha_composite(dbg)

    return debug_img