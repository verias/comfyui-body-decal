class BodyDecalCompositePreset:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": ([
                    "tattoo",
                    "dark_tattoo",
                    "glow_circuit",
                    "soft_body_paint",
                    "scar",
                    "clothing_logo",
                    "makeup",
                ],),

                "opacity": ("FLOAT", {
                    "default": 0.75,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
            }
        }

    RETURN_TYPES = ("BODY_DECAL_COMPOSITE_PRESET",)
    RETURN_NAMES = ("composite_preset",)
    FUNCTION = "make_preset"
    CATEGORY = "image/postprocessing/body decal"

    def make_preset(self, preset, opacity):
        presets = {
            "tattoo": {
                "blend_mode": "multiply",
                "opacity": opacity,
            },
            "dark_tattoo": {
                "blend_mode": "multiply",
                "opacity": opacity,
            },
            "glow_circuit": {
                "blend_mode": "screen",
                "opacity": opacity,
            },
            "soft_body_paint": {
                "blend_mode": "overlay",
                "opacity": opacity,
            },
            "scar": {
                "blend_mode": "overlay",
                "opacity": opacity,
            },
            "clothing_logo": {
                "blend_mode": "normal",
                "opacity": opacity,
            },
            "makeup": {
                "blend_mode": "overlay",
                "opacity": opacity,
            },
        }

        return (presets.get(preset, presets["tattoo"]),)