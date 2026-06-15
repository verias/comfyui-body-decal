import numpy as np

def screen_blend(base, overlay, alpha):
    blended = 1.0 - (1.0 - base) * (1.0 - overlay)
    return base * (1.0 - alpha) + blended * alpha

def add_blend(base, overlay, alpha):
    blended = np.clip(base + overlay, 0.0, 1.0)
    return base * (1.0 - alpha) + blended * alpha

def normal_blend(base, overlay, alpha):
    return base * (1.0 - alpha) + overlay * alpha

def multiply_blend(base, overlay, alpha):
    blended = base * overlay
    return base * (1.0 - alpha) + blended * alpha

def overlay_blend(base, overlay, alpha):
    blended = np.where(
        base <= 0.5,
        2.0 * base * overlay,
        1.0 - 2.0 * (1.0 - base) * (1.0 - overlay),
    )
    return base * (1.0 - alpha) + blended * alpha