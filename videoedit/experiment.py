"""Versioned settings for controlled comparisons. The agent sees all enabled tools."""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PIXELS = ("geometry", "tone", "surface", "memory")
HISTORY = ("clean", "refresh")


@dataclass(frozen=True)
class Experiment:
    pixel_tools: tuple = PIXELS
    edit_steps: tuple = (2, 3)
    history_tools: tuple = HISTORY
    allow_revision: bool = True
    recent_blocks: int = 5
    pixel_gain: float = 1.0
    refresh_strength: float = 1.0
    refresh_static: float = 0.85
    color_gain: float = 0.9
    light_gain: float = 0.55
    diagnostics: bool = False
    preserve_dynamics: bool = False
    material_feedback: bool = False
    literal_prompt: bool = False

    def __post_init__(self):
        for name, allowed in (
            ("pixel_tools", PIXELS),
            ("edit_steps", (2, 3)),
            ("history_tools", HISTORY),
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, (list, tuple))
                or any(type(x) is not type(allowed[0]) or x not in allowed for x in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"Invalid {name}. Choose a unique subset of {allowed}")
            object.__setattr__(self, name, tuple(values))
        for key in (
            "allow_revision",
            "diagnostics",
            "preserve_dynamics",
            "material_feedback",
            "literal_prompt",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"Expected a boolean for {key}")
        if type(self.recent_blocks) is not int or not 1 <= self.recent_blocks <= 5:
            raise ValueError("recent_blocks must be 1..5 in addition to B1")
        for key in ("pixel_gain", "refresh_strength", "refresh_static", "color_gain", "light_gain"):
            v = getattr(self, key)
            cap = 2 if key == "pixel_gain" else 1
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= cap:
                raise ValueError(f"Invalid {key}, expected [0,{cap}]")
            if v == 0 and key in ("pixel_gain", "refresh_strength"):
                raise ValueError(f"Disable the corresponding tool instead of setting {key} to zero")

    @classmethod
    def parse(cls, config):
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or set(config) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown experiment option or malformed settings")
        return cls(**config)

    def data(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    def available(self, category, b):
        if not self.edit_steps:
            return []
        return [
            t
            for t in self.pixel_tools
            if not (
                (t == "surface" and category == "none")
                or (t == "memory" and (category not in ("dog", "horse") or b < 4))
            )
        ]

    def can_revise(self, category, b):
        return self.allow_revision and bool(self.available(category, b))

    def history(self, b, total, category):
        if category != "none" and 5 <= b < total:
            return ["full", *self.history_tools]
        return ["full"]

    def instruction(self):
        msg = """
The experiment settings in input.json constrain the tools above. Only use available_pixel_tools and next_history_choices. An empty pixel tool list disables edit. edit_steps limits edits, not observation. To edit at S3 request inspect at S2. pixel_gain scales the encoded residual. Native full context uses the first block and recent_blocks recent blocks. Follow can_revise even when other instructions mention revision."""
        if self.literal_prompt:
            msg += """
For this experiment the request is already the complete diffusion prompt. In plan copy request verbatim into prompt. Plan the shot, choose category and direct all subsequent decisions yourself."""
        if self.diagnostics:
            msg += """
If present, motion describes tracked 2D displacements in pixels per frame at width 416 (+x right, +y down), on masked foreground and nearby background. Small support, reflections, depth, perspective, turning or moving ground invalidate comparisons. relative_xy is subject minus background, not world speed. A frame edge near zero warns of clipping. Compare measured appearance on similar poses. Treat these as diagnostics only."""
        if self.preserve_dynamics:
            msg += """
Prioritize forward progress, phase changes of legs or wheels, camera parallax and persistent landmarks over cosmetic effects. Distinguish a tracked subject from a frozen scene. If a visible risk is accelerating, correct it before the next contact. Verify the next block. Avoid layering invented dust or masked textures to hide inconsistent motion. Keep plausible highlights, do not chase noise. Compare realized motion, edge clearance and material against the last accepted block, before repeating a correction."""
        if self.material_feedback:
            msg += """
The material table compares full resolution masked core (central torso) and lower (bottom 35% of the box) with accepted B1-3 medians at the SAME denoise stage and the last observation. Missing entries mean insufficient support. Each vector is [Lab L50, a50, b50, fine50, medium50, percent clipped in any RGB channel, percent yellow-green (a<-5 and b>12)]. Positive a means redder. Check the lower region separately, especially while the torso looks healthy. Confirm drift visually. Change in pose, spray, contact or illumination can confound these features. Prefer a smooth local correction before channels saturate. Track whether it survives on subsequent final frames. Avoid a repeated tug-of-war between camera movement and colour. Reassess before amplifying any correction."""
        return msg
