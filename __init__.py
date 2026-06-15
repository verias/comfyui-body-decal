print("[ComfyUI-Body-Decal] Loading...")
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__version__ = "1.0.0"

print(f"[ComfyUI-Body-Decal] Version {__version__}")
print("[ComfyUI-Body-Decal] Registering nodes...")

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]

for node_name in NODE_CLASS_MAPPINGS:
    print(f"  • {node_name}")
    
print(
    f"[ComfyUI-Body-Decal] Loaded "
    f"{len(NODE_CLASS_MAPPINGS)} nodes successfully."
)