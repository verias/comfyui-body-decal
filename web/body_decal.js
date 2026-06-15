// web/body_decal.js

import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "BodyDecal.ColorPicker",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "ColorRangeMask") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;

    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);

      this.addWidget("button", "Pick target color", null, async () => {
        if (!window.EyeDropper) {
          alert("EyeDropper API is not available in this browser.");
          return;
        }

        try {
          const eyeDropper = new EyeDropper();
          const result = await eyeDropper.open();

          const widget = this.widgets.find((w) => w.name === "target_color");

          if (widget) {
            widget.value = result.sRGBHex;
            this.setDirtyCanvas(true, true);
          }
        } catch (err) {
          console.warn("Color pick cancelled or failed:", err);
        }
      });

      return result;
    };
  },
});