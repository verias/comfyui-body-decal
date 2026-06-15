from .body_decal_apply import BodyDecalApply
from .color_range_mask import ColorRangeMask
from .mask_combine import MaskCombine
from .image_to_displacement import ImageToDisplacementMap
from .body_decal_region import BodyDecalRegion
from .body_decal_place import BodyDecalPlace
from .body_decal_surface_warp import BodyDecalSurfaceWarp
from .body_decal_composite import BodyDecalComposite
from .face_region_mask import FaceRegionMask
from .body_decal_composite_preset import BodyDecalCompositePreset

NODE_CLASS_MAPPINGS = {
    "BodyDecalApply": BodyDecalApply,
    "ColorRangeMask": ColorRangeMask,
    "BodyDecalMaskCombine": MaskCombine,
    "ImageToDisplacementMap": ImageToDisplacementMap,
    "BodyDecalRegion": BodyDecalRegion,
    "BodyDecalPlace": BodyDecalPlace,
    "BodyDecalSurfaceWarp": BodyDecalSurfaceWarp,
    "BodyDecalComposite": BodyDecalComposite,
    "FaceRegionMask": FaceRegionMask,
    "BodyDecalCompositePreset": BodyDecalCompositePreset,      
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BodyDecalApply": "Body Decal Apply (Advanced)",
    "ColorRangeMask": "Color Range Mask",
    "BodyDecalMaskCombine": "Body Decal Mask Combine",
    "ImageToDisplacementMap": "Image To Displacement Map",
    "BodyDecalRegion": "Body Decal Region",
    "BodyDecalPlace": "Body Decal Place",
    "BodyDecalSurfaceWarp": "Body Decal Surface Warp",
    "BodyDecalComposite": "Body Decal Composite",
    "FaceRegionMask": "Face Region Mask",
    "BodyDecalCompositePreset": "Body Decal Composite Preset",    
}