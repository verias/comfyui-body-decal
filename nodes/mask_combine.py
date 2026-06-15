class MaskCombine:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask_a": ("MASK",),
                "mask_b": ("MASK",),
                "mode": (["multiply", "add", "subtract", "max", "min"],),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "combine"
    CATEGORY = "image/masking/body decal"

    def combine(self, mask_a, mask_b, mode):
        import numpy as np
        import torch
        from PIL import Image
        from ..utils.image import resize_mask_array

        a = mask_a[0].detach().cpu().numpy().astype(np.float32)
        b = mask_b[0].detach().cpu().numpy().astype(np.float32)

        h, w = a.shape

        if b.shape != a.shape:
            b = resize_mask_array(b, w, h)

        if mode == "multiply":
            out = a * b
        elif mode == "add":
            out = np.clip(a + b, 0.0, 1.0)
        elif mode == "subtract":
            out = np.clip(a - b, 0.0, 1.0)
        elif mode == "max":
            out = np.maximum(a, b)
        else:
            out = np.minimum(a, b)

        return (torch.from_numpy(out.astype(np.float32))[None,],)