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
    physics: bool = False
    start_block: int = 1
    scene_gain: float = 0.72
    scene_anchor: int = 0
    view_anchor: int = 0
    continuity: bool = False
    lookahead: int = 0
    scan_stride: int = 0
    segment_frames: int = 0
    writeback: str = "base"

    def __post_init__(self):
        if self.writeback not in ("base", "spatial", "feedback", "bounded"):
            raise ValueError("Unknown pixel writeback method")
        if self.writeback in ("feedback", "bounded") and self.pixel_gain != 1:
            raise ValueError("Feedback is calibrated for unit pixel_gain")
        for value in (self.scan_stride, self.segment_frames):
            if type(value) is not int or not 0 <= value <= 6:
                raise ValueError("Expected 0 (disabled) or 1..6 frames")
        if self.scan_stride and not self.continuity:
            raise ValueError("Adaptive observations need continuity forecasts")
        for name, allowed in (
            (
                "pixel_tools",
                (*PIXELS, "field", "layers", "pose", "cabin", "scenery", "retime"),
            ),
            ("edit_steps", (2, 3)),
            ("history_tools", (*HISTORY, "scene")),
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, (list, tuple))
                or any(
                    type(x) is not type(allowed[0]) or x not in allowed for x in values
                )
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
            "physics",
            "continuity",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"Expected a boolean for {key}")
        if (
            type(self.lookahead) is not int
            or self.lookahead not in (0, 2, 3, 4)
            or (self.lookahead and not self.continuity)
        ):
            raise ValueError("lookahead needs continuity and a limit of 2..4 or zero")
        if type(self.view_anchor) is not int or self.view_anchor < 0:
            raise ValueError("view_anchor selects a committed block or zero to disable")
        if type(self.scene_anchor) is not int or self.scene_anchor not in (0, 3, 4):
            raise ValueError("scene_anchor selects latest (0), B3 or B4")
        if type(self.start_block) is not int or self.start_block < 1:
            raise ValueError("start_block must be a positive integer")
        if type(self.recent_blocks) is not int or not 1 <= self.recent_blocks <= 5:
            raise ValueError("recent_blocks must be 1..5 in addition to B1")
        for key in (
            "pixel_gain",
            "refresh_strength",
            "refresh_static",
            "color_gain",
            "light_gain",
            "scene_gain",
        ):
            v = getattr(self, key)
            cap = 2 if key == "pixel_gain" else 1
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= cap:
                raise ValueError(f"Invalid {key}, expected [0,{cap}]")
            if v == 0 and key in ("pixel_gain", "refresh_strength", "scene_gain"):
                raise ValueError(
                    f"Disable the corresponding tool instead of setting {key} to zero"
                )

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
        return {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in asdict(self).items()
            if (v or k not in ("scan_stride", "segment_frames"))
            and (k != "writeback" or v != "base")
        }

    def available(self, category, b, missing_masks=None):
        if not self.edit_steps or b < self.start_block:
            return []
        return [
            t
            for t in self.pixel_tools
            if not (
                (
                    t in ("surface", "field", "layers", "scenery")
                    and (category == "none" or (self.continuity and missing_masks))
                )
                or (
                    t in ("pose", "cabin", "memory")
                    and self.continuity
                    and missing_masks
                )
                or (t == "retime" and b != 1)
                or (t == "scenery" and missing_masks)
                or (t in ("pose", "cabin") and (category != "car" or b < 2))
                or (t == "memory" and (category not in ("dog", "horse") or b < 4))
            )
        ]

    def can_revise(self, category, b):
        return self.allow_revision and bool(self.available(category, b))

    def history(self, b, total, category):
        if category == "none" or b >= total or b + 1 < self.start_block:
            return ["full"]
        return [
            "full",
            *(t for t in self.history_tools if b >= (4 if t == "scene" else 5)),
        ]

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
        if self.start_block > 1:
            msg += f"""
Observe and assess normally until B{self.start_block}. First permitted change, including history, is to B{self.start_block}."""
        if self.view_anchor:
            msg += """
view_trace reports 2D camera evidence against a fixed accepted end frame (anchor), recent committed medians, current median, last three (end), and robust slopes per block. cx, cy, width are image fractions. aspect is silhouette width/height. tilt is the rise in lower silhouette toward the right divided by span (+y down). Check banking and articulation before acting. balance is lower-region horizontal texture centroid in box coordinates. shift is median horizontal landmark displacement in box widths after removing box motion and scale. Check spread, points, valid detections and changing pose or occlusion. Missing means unknown. These proxies are NOT yaw angles. Confirm the anchor actually exemplifies the requested view. For fixed profile tracking, compare end to origin, extrapolate drift for the next two blocks, and cross-check against visible end surfaces, parallax and contact. Correct emerging persistent departures early. Do not erase requested camera motion, curves or depth. Describe measured change and uncertainty in existing risk evidence. Never accept gradual loss of the requested angle simply because it resembles the last block.
fill is the foreground fraction in the box. suspect counts discarded masks that abruptly expand and include background. Check the full image before acting on a jump or a low-support reversal. When approaching a boundary, project clearance at both support extremes, verify that the path continues ahead and check visibility of the far contacts.
If local_flow has upper and lower, these sample above and below the silhouette. In turns, compare identifiable landmarks across heights against the moving subject. Opposed flow with consistent near contacts may be parallax. Do not infer reversal from a global median alone.
When present, ridges lists [supporting columns at width 416, signed vertical gap from silhouette bottom in subject heights, slope] for strong bright ridges near the contact band. Positive gap means below. They can be shadows or edges of other objects. Identify the same physical boundary across frames and confirm the sign and side from pixels before acting. Do not equate detections with lanes.
When view.jpg exists it compares end-frame crops at common scale. At anchor time name two persistent landmarks in state.camera and estimate their horizontal positions as fractions of silhouette width. Keep a fixed target and update their positions against that target at each review. Use unknown if landmarks disappear. Check both ends against the prompt even if automatic feature matches are lost. On sustained view change, coordinate subject and surroundings early rather than only centering the subject. A smooth field proportional to sin(3.14159*clip(u)) shifts internal features while retaining silhouette endpoints. Keep displacements small, inspect shape and contacts, and reject a false recovery due to distortion."""
        if self.physics:
            msg += """
For this run extend the JSON examples above. At EVERY prediction add one top-level field "alarm" equal to stable, warning (projected risk), failure (already visible), or unknown. Use present evidence BEFORE changing this prediction. Give evidence for the label, and separate a possible future defect from a current one. At EVERY review extend state with three required strings "contact" (feet or tires vs local surface, stance/phase and uncertainty), "wake" (shadow, dust, spray, direction and origin or unknown), "status" (same four labels, realized result). No extra fields in plan. Keep each field concise.
Track signed direction and viewpoint against early accepted evidence, not just the last frame. Treat progressive view drift as a risk while the intended side still dominates. For tracking shots compare the ground on both sides, perspective expansion, fixed landmarks, wheel or foot contacts, trailing effects and occlusion. Do not infer a reversal from yaw, airborne feet, road curvature or camera motion alone. Don't recentre a drifting subject while moving the road with it. A rig shift should affect all layers together. Prefer preventing a wrong turn to stretching a side view or freezing the background.
When local_flow is present vectors are medians in pixels/frame at width 416, +x right +y down, followed by number of valid frame pairs. body is eroded upper torso, base the lowest foreground band (may move independently), left/right are unmasked strips flanking the subject near the bottom of its box. These are not identified contacts or a reconstructed road. Sparse, reflecting, blurred or moving surfaces can mislead. Prior and early only include accepted final observations."""
        if "field" in self.pixel_tools or "layers" in self.pixel_tools:
            msg += """
For a detected subject the field program is "field:car:sx,sy,bx,by" (use exact category). Four FORWARD displacements in pixels at width 416, positive right/down, for the subject with soft surrounding contact/shadow halo, then for the rest of the image. Variables x,y,t as usual, u,v relative to the tracked box (0..1 inside, extending outside). Same numeric functions, max 480 syntax nodes. One continuous warp, not a pasted cutout. Each component limited to +/-24, automatically multiplied by t, tapered at borders. Use a constant for a velocity change over this block, a spatial function to adapt to depth, bend, plume or parallax. Equal vectors pan the rig. Use gentle differences to avoid stretching. Use only with reliable mask support. Never invent a wake or substitute an old frame for a moving surface."""
        if "layers" in self.pixel_tools:
            msg += """
When layers is listed, "layers:car:sx,sy,bx,by" uses the same syntax and units as field. It separates the masked subject and nearby dark attached shadows from the ground and fills newly exposed strips. Prefer this only when a continuous warp would pull the lane under the vehicle with it and the mask is reliable. Watch for halos, disconnected shadows and flicker. Missing detections fall back to a continuous warp."""
        if "scenery" in self.pixel_tools:
            msg += """
For a visible upcoming path conflict consider an early S2 nonlinear reconstruction of the surrounding scene. Use scenery:car:dx,dy,weight,feather (substitute the actual subject class). Write a spatial velocity field in FORWARD pixels at width 416 (+right,+down, clamped to +/-96 and +/-60), spatial weight in [0,1] and a constant subject falloff width 10..64 in the same units. Variables x,y,t are normalized, u,v are box relative, extending outside. Same numeric functions, 480 nodes. The renderer multiplies by ramp(t), pins borders, detected subject and estimated attached shadow, integrates an inverse map and reduces strength across the block if local area distortion is extreme. Fields describe motion of background features, not sampling offsets. Use only with reliable masks. Keep required turns and parallax. Move pavement, markings, wall and distant terrain coherently. Do not flatten a winding road, rotate the shot, move markings through wheels or reverse landmark flow. Compare draft, polished output, and following blocks for all of these. If already lost, rewind before the drift."""
            msg += """
Optionally append a fifth numeric literal pan_x (-24..24 preview pixels) for a horizontal framing correction applied to ALL surfaces after the background warp, linearly introduced across this block. Leave it zero unless lead room or tracking is at risk. Scenery metrics describe the background warp before this pan. A sixth integer 1 lets pixels slide along the boundary while preventing motion across it, e.g. to adjust a lane up to the right edge. Default 0 fixes the entire border. Append two more numeric constants subject_x,subject_y (both -16..16 at width 416) after pan and edge to also steer the subject with its contact shadow relative to the frame before pan. Example syntax scenery:car:dx,dy,weight,feather,pan,edge,subject_x,subject_y. All share one map. Use gentle offsets, avoid dragging lines near wheels. Check the tangent of the near lane and its clearance from contact points separately from the distant bend."""
        if "scene" in self.history_tools:
            ref = (
                f"fixed B{self.scene_anchor}"
                if self.scene_anchor
                else "the latest block"
            )
            msg += f"""
Review may choose scene when listed. Use before a predicted loss of shot direction, contact rhythm or motion when B1/B2 exemplify the intended action. For the NEXT block only the renderer guides the whole scene toward a second prediction using accepted B1, B2 and {ref} on the SAME noisy input as long history. Influence increases away from the seam, stops before final polish. This may recover a tracking viewpoint or reintroduce outdated motion. Check turn, ground parallax and seam before repeating. It cannot reliably undo an established reversal. Prefer full when motion and view are healthy."""
        if "cabin" in self.pixel_tools:
            msg += """
When cabin is available use cabin:car:reference_block,gain,dx,dy for early unwanted yaw in a steady tracking shot. Use only if the last frame of that earlier block clearly shows the intended angle. Gain in (0,1], offsets within +/-24 preview pixels. It borrows upper body structure, fades on incompatible silhouettes and moves the current subject with attached shadows. Never use a stable camera angle to justify sliding across lanes. Inspect wheels and occlusion at full contact. Do not apply to an already lost viewpoint."""
        if "pose" in self.pixel_tools:
            msg += """
When pose is available use pose:car:reference_block,gain,dx,dy only for emerging unwanted yaw of a rigid car in a fixed tracking view. Choose a verified earlier block with the required view. Gain in (0,1], end offsets in preview pixels within +/-24. Aligns an earlier body prior to the predicted box. The road, shadows and lowest contacts remain live. Prefer S2. Do not use on actual required turns, unreliable masks or already incompatible views. Check artifacts, wheelbase, contact, duplicated features and frozen reflections after use."""
        if self.scan_stride:
            msg += f"""
Use the whole-video plan for identity, shot, environment and material constraints. Predict their interaction 2–4 blocks ahead. In each continuing forecast optionally set scan=[stride,[first,last],...] for the NEXT S2 contact sheet. Stride 1..{self.scan_stride}, at most six dense windows of 1–6 frames each. Default [1]. First and last are always shown. Request dense observations for contacts, reversals, occlusions, uncertain phases and handoffs. Use wider spacing only for predictable motion. Inspect at S3 for all frames when coarse sampling is inconclusive. Revisions and final review retain all frames. One shared block is generated regardless of observation spacing."""
        if self.segment_frames:
            msg += f"""
For phase-specific corrections use a single program string of up to 12 @first-last:body clauses separated by semicolons. Indices are one-based inclusive within the current RGB block. Each window is 1..{self.segment_frames} frames. Use any enabled geometry, tone, field, layers or surface body. t still spans the WHOLE block. Use a different moving region, direction and feather for each phase as needed. Overlaps compose in written order. Omit good intervals. Observe the affected frames and neighbors before editing. Leave broad continuous changes as one ordinary program. All actions share one writeback. Check adjacent frames for unintended spill, split limbs, motion or contact changes after polish."""
        return msg
