import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..utils.image import tensor_to_pil, pil_to_tensor, pil_mask_to_comfy_mask, resize_mask_array
from ..utils.pose import NOSE, NECK, R_EAR, L_EAR, valid_point, get_people_from_pose, choose_largest_person


def get_face_points_from_person(person):
    pts = person.get("face_keypoints_2d", [])
    if not pts:
        return None

    arr = np.array(pts, dtype=np.float32).reshape((-1, 3))
    valid = arr[arr[:, 2] > 0.10]

    if len(valid) < 8:
        return None

    return valid[:, :2]


def fallback_face_box(kpts):
    nose = valid_point(kpts, NOSE)
    neck = valid_point(kpts, NECK)
    r_ear = valid_point(kpts, R_EAR)
    l_ear = valid_point(kpts, L_EAR)

    if nose is None:
        return None

    if r_ear is not None and l_ear is not None:
        x1 = min(r_ear[0], l_ear[0])
        x2 = max(r_ear[0], l_ear[0])
        w = x2 - x1
        y1 = nose[1] - w * 0.75
        y2 = nose[1] + w * 0.85
        return x1, y1, x2, y2

    if neck is not None:
        h = abs(neck[1] - nose[1]) * 1.8
        w = h * 0.75
        cx = nose[0]
        cy = nose[1]
        return cx - w / 2, cy - h * 0.55, cx + w / 2, cy + h * 0.75

    return None


def expanded_box_from_points(points, expand=0.15):
    x1 = float(points[:, 0].min())
    x2 = float(points[:, 0].max())
    y1 = float(points[:, 1].min())
    y2 = float(points[:, 1].max())

    w = x2 - x1
    h = y2 - y1

    x1 -= w * expand
    x2 += w * expand
    y1 -= h * expand
    y2 += h * expand

    return x1, y1, x2, y2


class FaceRegionMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pose_keypoint": ("POSE_KEYPOINT",),

                "face_region": ([
                    "face_full",
                    "face_left",
                    "face_right",
                    "forehead",
                    "eye_band",
                    "mouth_area",
                ],),

                "expand": ("FLOAT", {"default": 0.12, "min": -0.5, "max": 1.0, "step": 0.01}),
                "feather": ("INT", {"default": 8, "min": 0, "max": 80, "step": 1}),
                "invert": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "limit_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("mask", "debug_image")
    FUNCTION = "make_face_mask"
    CATEGORY = "image/masking/body decal"

    def make_face_mask(
        self,
        image,
        pose_keypoint,
        face_region,
        expand,
        feather,
        invert,
        debug,
        limit_mask=None,
    ):
        base = tensor_to_pil(image).convert("RGB")
        W, H = base.size

        people = get_people_from_pose(pose_keypoint)
        if not people:
            empty = Image.new("L", (W, H), 0)
            return pil_mask_to_comfy_mask(empty), image

        person = people[0]
        face_points = get_face_points_from_person(person)

        kpts = choose_largest_person(people)

        if face_points is not None:
            x1, y1, x2, y2 = expanded_box_from_points(face_points, expand)
        else:
            box = fallback_face_box(kpts)
            if box is None:
                empty = Image.new("L", (W, H), 0)
                return pil_mask_to_comfy_mask(empty), image
            x1, y1, x2, y2 = box

        x1 = max(0, min(W - 1, x1))
        x2 = max(0, min(W - 1, x2))
        y1 = max(0, min(H - 1, y1))
        y2 = max(0, min(H - 1, y2))

        fw = x2 - x1
        fh = y2 - y1
        cx = (x1 + x2) / 2.0

        mask = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(mask)

        if face_region == "face_full":
            draw.ellipse((x1, y1, x2, y2), fill=255)

        elif face_region == "face_left":
            draw.ellipse((x1, y1, cx + fw * 0.08, y2), fill=255)

        elif face_region == "face_right":
            draw.ellipse((cx - fw * 0.08, y1, x2, y2), fill=255)

        elif face_region == "forehead":
            draw.ellipse((x1, y1, x2, y1 + fh * 0.48), fill=255)

        elif face_region == "eye_band":
            draw.rounded_rectangle(
                (x1, y1 + fh * 0.28, x2, y1 + fh * 0.58),
                radius=int(max(4, fw * 0.08)),
                fill=255,
            )

        elif face_region == "mouth_area":
            draw.ellipse((x1 + fw * 0.18, y1 + fh * 0.50, x2 - fw * 0.18, y2), fill=255)

        if limit_mask is not None:
            mask_arr = np.asarray(mask).astype(np.float32) / 255.0
            lm = limit_mask[0].detach().cpu().numpy().astype(np.float32)

            if lm.shape != mask_arr.shape:
                lm = resize_mask_array(lm, W, H)

            mask_arr *= lm
            mask = Image.fromarray(np.clip(mask_arr * 255, 0, 255).astype(np.uint8), "L")

        if invert:
            mask_arr = 1.0 - (np.asarray(mask).astype(np.float32) / 255.0)
            mask = Image.fromarray(np.clip(mask_arr * 255, 0, 255).astype(np.uint8), "L")

        if feather > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))

        debug_img = base.convert("RGBA")

        if debug:
            overlay_arr = np.zeros((H, W, 4), dtype=np.uint8)
            mask_vis = np.asarray(mask).astype(np.float32) / 255.0
            overlay_arr[:, :, 0] = 255
            overlay_arr[:, :, 1] = 0
            overlay_arr[:, :, 2] = 255
            overlay_arr[:, :, 3] = np.clip(mask_vis * 120, 0, 255).astype(np.uint8)

            overlay = Image.fromarray(overlay_arr, "RGBA")
            debug_img.alpha_composite(overlay)

            dbg = ImageDraw.Draw(debug_img)
            dbg.rectangle((x1, y1, x2, y2), outline=(255, 255, 0, 255), width=2)

        return (
            pil_mask_to_comfy_mask(mask),
            pil_to_tensor(debug_img.convert("RGB")),
        )