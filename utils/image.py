import numpy as np
import torch
from PIL import Image


def tensor_to_pil(image_tensor):
    """
    Comfy IMAGE is usually [B,H,W,C], float 0-1.
    We use the first image in batch.
    """
    img = image_tensor[0].detach().cpu().numpy()
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def pil_to_tensor(img):
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None,]


def pil_mask_to_comfy_mask(mask):
    arr = np.asarray(mask.convert("L")).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None,]


def resize_mask_array(mask_arr, width, height):
    mask_img = Image.fromarray(np.clip(mask_arr * 255, 0, 255).astype(np.uint8))
    mask_img = mask_img.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(mask_img).astype(np.float32) / 255.0