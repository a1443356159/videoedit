## Optional background tools

In a worker script, use `from videoedit.director import background`. Images are uint8 RGB. Weights are in [0,1]. You supply the geometry and masks.

* `background.project_background(frame, source_xy, visible=1)` returns aligned RGB and confidence. Each target pixel holds its source (x,y) in an H×W×2 map. Visibility is in source coordinates. Outside the source, confidence is zero.
* `background.guide_structure(prediction, reference, confidence, sigma=...)` adds a masked low-frequency residual to one frame. Sigma is in pixels. Zero weight preserves the input at this step.
* `background.guide_from_history(video, branch, block, prediction, anchors, control=..., sigma=...)` returns guided RGB and coverage. Use the active branch and tuples of (earlier block, zero-based frame index, source_xy, visible). Control is in target coordinates. The most confident anchor wins, with earlier list entries preferred on ties.
* `background.background_view(rgb, foreground)` returns a diagnostic copy of a frame or clip with marked pixels hidden in grey. It does not alter the render.
