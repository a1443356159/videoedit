"""Problem-oriented guidance, packaged separately from the renderer."""

import json
import re
from pathlib import Path

CARDS = {
    "texture": (
        "Plastic surface, lost detail, halos, or color drift",
        (
            "Compare the same surface at matching scale, illumination and pose. For remaining "
            "structure, video.detail adjusts bounded luminance bands inside a soft mask. For "
            "missing detail, align a reliable earlier video.rgb patch before video.transfer. "
            "Exclude occlusion, uncertain motion and edges. Check grooves and flicker at speed. "
            "A flat, blurred patch cannot recover real texture from sharpening alone."
        ),
    ),
    "history": (
        "Repeated drift after local edits, inherited material degradation",
        (
            "Try a different history on the same render prefix. read selects clean historical "
            "blocks. reread mixes another prediction of the same noisy state. patch_kv needs "
            "a donor latent aligned to the target historical slot. Check motion, viewpoint and "
            "scale for leakage. KV material recovery is experimental."
        ),
    ),
    "motion": (
        "Progress conflicts with orientation, slipping contact, reversed phase, odd flow",
        (
            "Measure the subject relative to nearby physical support, accounting for camera motion. "
            "Reflections and moving water may mislead. If layers disagree, try separate time and "
            "spatial sampling maps in an RGB hook. Protect plausible contact phase. Check seams "
            "and net progress. Mirroring text or reversing causal events can create new errors."
        ),
    ),
    "geometry": (
        "Bent boundaries, inconsistent perspective, parallax or approaching obstruction",
        (
            "Compare landmarks and support boundaries across video.rgb frames. Separate support, "
            "foreground and distant layers. Use different inverse spatial maps where needed. "
            "Keep consistent occlusions and the requested shot. Moving one boundary can leave "
            "other edges crossing the contact point later."
        ),
    ),
    "framing": (
        "Accumulating scale drift or cropping during an intended tracking shot",
        (
            "Estimate displacement within the sequence as well as error relative to a good "
            "reference. Where the intended shot permits, ease an offset or scale into the RGB "
            "hook. Re-estimate after rendering. A centered subject can still slide, lose natural "
            "gait or turn away from the requested viewpoint."
        ),
    ),
}

# Abstractions from accepted outputs only. Measurements belong to the current clip.
EXAMPLES = {
    "motion": """def phase_composite(frames, scene_indices, moving_indices, alpha):
    import numpy as np
    w = np.clip(alpha.astype('float32'), 0, 1)[..., None]
    w = w*w*(3-2*w)
    outer = frames[np.asarray(scene_indices)]
    inner = frames[np.asarray(moving_indices)]
    return np.rint(outer*(1-w) + inner*w).clip(0,255).astype('uint8')""",
    "geometry": """# Use a plate covering disocclusions and an inverse coordinate map.
def layer(frame, plate, source_xy, preserve):
    import cv2, numpy as np
    bg = cv2.remap(plate, source_xy.astype('float32'), None, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REFLECT_101)
    a = np.clip(preserve.astype('float32'), 0, 1)[...,None]
    return np.rint(frame*a + bg*(1-a)).clip(0,255).astype('uint8')""",
    "framing": """def ease_shift(rgb, dx, dy):
    import cv2, numpy as np
    h,w = rgb.shape[1:3]
    out = rgb.copy()
    for i, frame in enumerate(rgb):
        t = (i+1)/len(rgb)
        m = np.float32([[1,0,t*dx],[0,1,t*dy]])
        out[i] = cv2.warpAffine(frame,m,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    return out""",
}

# Frozen sentence starts, grouped by source. No mailbox/tool restrictions in the text arm.
SOURCES = {
    "skills/video-generate/SKILL.md": [
        "At prediction, compare",
        "Preserve movement.",
        "Review the realized frames",
        "Check that a change of viewpoint",
    ],
    "videoedit/prompts/director.md": [
        "Preserve the user's intent.",
        "Prefer a visible sustained action",
        "Check the latest state",
        "Separate camera motion",
        "Compare identity, colour",
        "Distinguish changing illumination",
        "Estimate whether the next block",
    ],
    "videoedit/prompts/active.md": [
        "Check motion in local",
        "Check accumulating colour",
        "Compare predictions at",
        "Exposure, view",
        "Waves are not",
        "Avoid reversing natural turns",
        "Identify what the diffusion",
        "An intervention changes",
    ],
    "videoedit/experiment.py": [
        "Prioritize forward progress",
        "Distinguish a tracked subject",
        "If a visible risk",
        "Verify the next block.",
        "Avoid layering",
        "Keep plausible",
        "Compare realized motion",
        "Confirm drift visually",
        "Change in pose",
        "Prefer a smooth local",
        "Track whether it survives",
        "Reassess before amplifying",
    ],
}


def old_text(root):
    for name, starts in SOURCES.items():
        raw = (Path(root) / name).read_text(encoding="utf8")
        for start in starts:
            sentence = re.search(re.escape(start.removesuffix(".")) + r"[^.]*\.", raw)
            if not sentence:
                raise ValueError(f"Missing excerpt: {name} {start}")
            yield name, sentence.group()


def provision(dest, arm, root=None):
    if arm not in ("A", "B", "C", "D"):
        raise ValueError("Unknown study arm")
    if arm == "B":
        return "\n".join(s for _, s in old_text(root))
    if arm in ("C", "D"):
        items = {k: {"symptom": t, "method": m} for k, (t, m) in CARDS.items()}
        if arm == "D":
            for key, code in EXAMPLES.items():
                items[key]["example"] = code
        (dest / "methods.json").write_text(json.dumps(items), encoding="utf8")
        with (dest / "api.md").open("a", encoding="utf8") as api:
            api.write(
                "\n## Optional reference\nAfter inspecting the images you can look up relevant "
                "interventions. List symptoms with python client.py --methods, then use "
                "python client.py --methods KEY for one short entry."
            )
            if arm == "D":
                api.write(
                    " Use python client.py --example KEY for a template where available."
                )
            api.write("\n")
    return ""
