"""Self Forcing DMD EMA. Run with model assets and the upstream checkout in cwd."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from videoedit.experiment import Experiment
from videoedit.motion import motion

from .sf_model import DT, F, Rollout, encode, encode_prompts, load_net, load_vae


def u8(x):
    return (255 * x.clamp(0, 1)).round().byte().cpu().numpy()


def store(path, frames, size=None):
    path.mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(frames, 1):
        if size:
            x = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(path / f"{i:02}.jpg"), x[:, :, ::-1], [1, 95]):
            raise OSError(path)


def condition(r, c):
    if r.condition is not c:
        r.condition = c
        r.cross = [{"is_init": False} for _ in r.net.blocks]


def prefill(r, history, base):
    """One anchor plus five recent blocks. Recompute all keys after a fork."""
    condition(r, base)
    for kv in r.kv:
        kv["global_end_index"].zero_()
        kv["local_end_index"].zero_()
    short = history if len(history) <= 6 else history[:1] + history[-5:]
    for i, z in enumerate(short):
        r.commit(i, z)
    return len(short)


def speculate(r, base, seed, history, vae, decode, b, count, path, recent):
    """One counterfactual. No director, writes to the live cache, or branch selection."""
    saved = vae.model._feat_map
    rows, hashes = [], []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        try:
            vae.model._feat_map = [
                v.clone() if torch.is_tensor(v) else v for v in saved
            ]
            scratch = Rollout(r.net, base, seed)
            shadow = list(history)
            for j in range(b + 1, b + count + 1):
                if len(shadow) > recent + 1:
                    shadow = shadow[:1] + shadow[-recent:]
                z = scratch.sample(prefill(scratch, shadow, base), noise_index=j - 1)
                frames = u8(decode(z))
                hashes.append(hashlib.sha256(frames.tobytes()).hexdigest())
                panel = np.hstack(
                    [
                        cv2.resize(frames[i], (312, 180), interpolation=cv2.INTER_AREA)
                        for i in (0, 3, 7, -1)
                    ]
                )
                cv2.putText(
                    panel,
                    f"B{j}",
                    (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )
                rows.append(panel)
                shadow.append(z)
        finally:
            vae.model.clear_cache()
            vae.model._feat_map = saved
    if not cv2.imwrite(str(path / "future.jpg"), np.vstack(rows)[:, :, ::-1], [1, 94]):
        raise OSError(path)
    (path / "future.json").write_text(
        json.dumps(
            {
                "source": b,
                "through": b + count,
                "seed": seed,
                "history": "full",
                "rgb_sha256": hashes,
            }
        )
    )


@torch.inference_mode()
def render(task, branch, out, prefix=None, controller=None, *, weights=None, probe=None):
    start = branch["start"]
    out = Path(out)
    seed = branch.get("seed", task["seed"])
    prompts = {"base": task["prompt"]}
    periods = branch["timeline"]
    for i, d in enumerate(periods):
        if d["prompt"] != task["prompt"]:
            prompts[str(i)] = d["prompt"]
    if weights is None:
        texts = encode_prompts(prompts)
        r = Rollout(load_net(), texts["base"], seed)
        vae = load_vae()
    else:
        # Share only frozen parameters and text. Always rebuild KV, scheduler and decoder state.
        net, vae, embeddings = weights
        texts = {k: embeddings[v] for k, v in prompts.items()}
        r = Rollout(net, texts["base"], seed)
    vae.model.clear_cache()
    history, tail = [], []
    anchors, memories = [], {}
    pose_cache = {}
    policy = branch.get("history")
    category = task.get("director_category", "none")
    directed = controller is not None and hasattr(controller, "review")
    settings = Experiment.parse(task.get("experiment")) if directed else Experiment()
    tools = {}
    material_trace = scene = local_trace = view_trace = None
    if directed and category != "none":
        from videoedit.subject import masks

        from .palette_history import PaletteHistory
        from .refresh import Refresh

        if settings.view_anchor:
            from videoedit.viewpoint import ViewTrace

            view_trace = ViewTrace(settings.view_anchor, settings.continuity)
        if settings.physics:
            from videoedit.contact import LocalTrace

            local_trace = LocalTrace(strata=bool(settings.view_anchor))

        if "scene" in settings.history_tools:
            from .scene import Scene

            scene = Scene(Rollout(r.net, texts["base"], seed), settings.scene_gain, settings.scene_anchor)

        if settings.material_feedback:
            from videoedit.shot_metrics import MaterialTrace

            material_trace = MaterialTrace()

        if "refresh" in settings.history_tools:
            tools["refresh"] = Refresh(
                {
                    "strength": settings.refresh_strength,
                    "static": settings.refresh_static,
                },
                r,
                vae,
                category,
            )
        if "clean" in settings.history_tools:
            tools["clean"] = PaletteHistory(
                {
                    "color_gain": settings.color_gain,
                    "light_gain": settings.light_gain,
                    "color_cap": 14,
                    "light_cap": 22,
                    "blur": 6,
                },
                vae,
            )
    recent, measurements, token_masks = {}, {}, {}

    def remember(i, frames):
        if i <= 3:
            anchors.append(u8(frames)[1::3].copy())
        if policy and (i <= 3 or i >= start - 5):
            recent[i] = history[-1]
            if i - 5 > 3:
                recent.pop(i - 5, None)
                token_masks.pop(i - 5, None)
            if policy["method"] != "fixed":
                from videoedit.retention import measure

                measurements[i] = measure(
                    u8(frames),
                    policy["category"],
                    token_masks=token_masks if policy["method"] == "local" else None,
                    block=i,
                )

    def material(program, block):
        if not program.strip().startswith("memory:"):
            return None
        if block <= 3:
            raise ValueError("Commit blocks 1-3 before using memory")
        from videoedit.coat import Coat
        from videoedit.subject import masks

        name = program.split(":")[1]
        if name not in memories:
            rgb = np.concatenate(anchors)
            memories[name] = Coat(rgb, masks(rgb, name))
        return memories[name]

    cv2.setNumThreads(1)

    def decode(z):
        return vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1) * 0.5 + 0.5

    for b in range(1, start):
        z = torch.load(Path(prefix) / f"b{b:04}/latent.pt", map_location="cuda", weights_only=True)
        if scene is not None:
            scene.anchor(b, z)
        history.append(z)
        history = history[:1] + history[-5:] if len(history) > 6 else history
        tail = (tail + [decode(z)])[-2:]
        if view_trace is not None and (b == settings.view_anchor or b >= start - 4):
            frames = u8(tail[-1])
            view_trace.commit(b, *view_trace.measure(b, frames, masks(frames, category)))
        remember(b, tail[-1])
    begin = time.monotonic()
    b = start
    while b <= task["blocks"]:
        p = out / f"b{b:04}"
        p.mkdir(parents=True, exist_ok=True)
        if directed and hasattr(controller, "before_history"):
            controller.before_history(b)
        admission = {}
        selected = history
        if policy:
            from videoedit.retention import route

            kept, scores = route(policy, measurements, b)
            if policy["method"] == "local":
                kept = sorted({1} | set(range(max(1, b - 5), b)))
            selected = [recent[i] for i in kept]
            admission = {"context": kept, "scores": scores}
        refine = None
        if directed:
            if material_trace is not None:
                admission["material"] = {}
            kept = sorted(
                ({1} if b > 1 else set()) | set(range(max(1, b - settings.recent_blocks), b))
            )
            if len(history) > len(kept):
                selected = history[:1] + history[-settings.recent_blocks :]
            admission.update(history=controller.history, kept=kept, b=b)
            if controller.history == "scene":
                scene.apply(kept, selected, admission)
                refine = scene.refine
            elif controller.history != "full":
                tool = tools[controller.history]
                original = selected
                selected, _ = tool.apply(r, kept, selected, admission)
                if controller.history == "clean" and getattr(controller, "track", False):
                    # Measure *after* conversion back to the model dtype.
                    admission["read_rms"] = torch.stack([
                        (z.float() - old.float()).square().mean()
                        for z, old in zip(selected, original, strict=True)
                    ]).mean().sqrt().item()
                refine = getattr(tool, "refine", None)
        pos = prefill(r, selected, texts["base"])
        if policy and policy["method"] == "local":
            from videoedit.retention import trim_tokens

            drop = [
                i
                for i in kept
                if i > policy["anchors"]
                and i < b - policy["recent"]
                and scores[i] < policy["threshold"]
            ]
            mask = np.concatenate(
                [token_masks[i] if i in drop else np.zeros_like(token_masks[i]) for i in kept]
            )
            admission.update(masked_blocks=drop, removed_tokens=trim_tokens(r.kv, mask))
        current = next(i for i, d in enumerate(periods) if d["first"] <= b <= d["last"])
        key = str(current)
        seed = periods[current]["seed"]
        r.seed = seed
        if key not in texts:
            key = "base"
        condition(r, texts[key])
        edits = {e["step"]: e for e in branch.get("edits", []) if e["block"] == b}
        events = []

        def tap(
            j,
            z,
            *,
            b=b,
            edits=edits,
            p=p,
            tail=tail,
            events=events,
            admission=admission,
        ):
            request = controller is not None and controller.wants(b, j)
            if not request and j not in edits and j not in task.get("previews", [2, 3]):
                return z
            saved = [v.clone() if torch.is_tensor(v) else v for v in vae.model._feat_map]
            x = decode(z)
            raw = u8(x)
            store(p / f"step{j}", raw, (416, 240))
            diagnostics = {}
            soft = None
            if material_trace is not None or (
                request
                and directed
                and (
                    settings.diagnostics or local_trace is not None
                    or view_trace is not None or "scenery" in settings.pixel_tools
                )
                and category != "none"
            ):
                soft = masks(raw, category)
                if material_trace is not None:
                    stage = f"S{j}"
                    record = material_trace.measure(stage, raw, soft)
                    admission["material"][stage] = record
                    diagnostics["material"] = record
                if request and local_trace is not None:
                    diagnostics["local_flow"] = local_trace.observe(raw, soft)
                if request and view_trace is not None:
                    diagnostics["view_trace"] = view_trace.measure(b, raw, soft)[0]
                if request and settings.diagnostics:
                    diagnostics["motion"] = motion(raw, soft)
                if request and ("scenery" in settings.available(category, b) or settings.continuity):
                    diagnostics["scenery_missing_frames"] = [
                        i for i, mask in enumerate(soft, 1) if (mask > 0.55).sum() < 100
                    ]
                    if settings.continuity and diagnostics.get("view_trace",{}).get("suspect"):
                        diagnostics["scenery_missing_frames"] = list(range(1,len(raw)+1))
            if request and directed and settings.continuity:
                from videoedit.continuity import survey
                diagnostics["survey"] = survey(raw)
                admission.setdefault("survey", {})[f"S{j}"] = diagnostics["survey"]
            if request and directed and getattr(controller, "track", False):
                from videoedit.tracking import effect

                if controller.history == "refresh" and j >= 2 and "delta2" not in admission:
                    admission["refresh_skipped"] = True
                diagnostics["history_effect"] = effect(admission, j)
            if request:
                program = (
                    controller.decide(out, b, j, diagnostics=diagnostics)
                    if diagnostics
                    else controller.decide(out, b, j)
                )
                if program:
                    edits[j] = {"program": program}
            if j in edits:
                from videoedit.pixels import apply

                program = edits[j]["program"]
                warp_stats = {}
                phase_stats = []
                bank = material(program, b)
                if program.strip().startswith(("pose:", "cabin:")):
                    from videoedit.pose import guide, parameters
                    from videoedit.subject import masks as segment

                    ref, gain, dx, dy = parameters(program, b)
                    if ref not in pose_cache:
                        files = sorted((out / f"b{ref:04}" / "frames").glob("*.jpg"))
                        if len(files) != (9 if ref == 1 else 12):
                            raise ValueError("Incomplete pose reference")
                        ref_rgb = np.stack([cv2.imread(str(f))[:, :, ::-1] for f in files])
                        pose_cache.clear()
                        pose_cache[ref] = ref_rgb, segment(ref_rgb, "car")
                    current_mask = soft if category == "car" and soft is not None else segment(raw, "car")
                    target = guide(raw, current_mask, *pose_cache[ref], gain, dx, dy,
                                   cabin=program.strip().startswith("cabin:"))
                else:
                    target = apply(
                        program, raw, [u8(f) for f in tail], memory=bank,
                        subject_masks=soft if program.strip().startswith(f"scenery:{category}:") else None,
                        warp_stats=warp_stats,
                        phase_stats=phase_stats,
                    )
                delta = target.astype(np.float32) - raw
                if not delta.any():
                    raise ValueError(f"Empty edit at {b}/{j}")
                # Align the last three causal latents to the same 1+4k window.
                X = torch.cat(tail + [x])[-33:].contiguous().float()
                Y = X.clone()
                Y[-len(raw) :] = (
                    X[-len(raw) :] + torch.tensor(delta, device=X.device) / 255
                ).clamp(0, 1)
                ycode = encode(vae, Y.to(DT))[:, -F:]
                dz = (ycode - encode(vae, X.to(DT))[:, -F:]).float()
                if directed:
                    dz *= settings.pixel_gain
                previous_z = z
                z = (z.float() + dz).to(DT)
                mode = settings.writeback if directed else branch.get("writeback", "base")
                if probe is not None or mode != "base":
                    from .writeback import refine as adjust

                    def inspect(candidate):
                        vae.model.clear_cache()
                        vae.model._feat_map = [
                            v.clone() if torch.is_tensor(v) else v for v in saved
                        ]
                        return decode(candidate)

                    started = time.monotonic()
                    z = adjust(
                        mode, previous_z, z, X, Y, len(raw), ycode, inspect,
                        lambda pixels: encode(vae, pixels.to(DT))[:, -F:],
                    )
                    if probe is not None:
                        probe.writeback(
                            b, j, previous_z, z, x.float(), Y[-len(raw):], inspect(z), started
                        )
                if directed or mode != "base":
                    # Report the actual change after model-precision rounding.
                    dz = z.float() - previous_z.float()
                events.append(
                    {
                        "step": j,
                        **({"writeback": mode} if mode != "base" else {}),
                        **({"program": program} if directed else {}),
                        "rgb_mae": float(np.abs(delta).mean()),
                        "latent_rms": dz.square().mean().sqrt().item(),
                        **(
                            {
                                "phases": phase_stats,
                                "frame_mae": np.abs(delta)
                                .mean(axis=(1, 2, 3))
                                .tolist(),
                            }
                            if phase_stats
                            else {}
                        ),
                        **({"scenery": warp_stats} if warp_stats else {}),
                        **(
                            {"anchor": bank.anchor, "area_loss": bank.loss}
                            if bank is not None
                            else {}
                        ),
                    }
                )
                store(p / f"draft{j}", target, (416, 240))
            vae.model.clear_cache()
            vae.model._feat_map = saved
            return z

        z = r.sample(pos, tap, noise_index=b - 1, refine=refine)
        # A draft cannot update anchors, history, or material estimators before review.
        if directed:
            before_decode = [v.clone() if torch.is_tensor(v) else v for v in vae.model._feat_map]
        x = decode(z)
        if probe is not None:
            probe.final(b, x)
        assert len(x) == (9 if b == 1 else 12)
        rgb = u8(x)
        store(p / "frames", rgb)
        alpha = None
        if (
            directed
            and (
                settings.diagnostics or material_trace is not None
                or local_trace is not None or view_trace is not None
            )
            and category != "none"
        ):
            soft = masks(rgb, category)
            if view_trace is not None:
                admission["view_trace"], samples = view_trace.measure(b, rgb, soft)
            if local_trace is not None:
                admission["local_flow"] = local_trace.observe(rgb, soft)
            if settings.diagnostics:
                admission["motion"] = motion(rgb, soft)
            if material_trace is not None:
                admission["material"]["final"] = material_trace.measure("final", rgb, soft)
            alpha = np.rint(255 * soft).astype(np.uint8)
        if directed and settings.continuity:
            from videoedit.continuity import survey
            admission.setdefault("survey", {})["final"] = survey(rgb)
        (p / "events.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "block": b,
                    "prompt_key": key,
                    "frames": len(x),
                    "steps": r.ts,
                    "edits": events,
                    **admission,
                }
            )
        )
        if directed and not controller.review(p, b):
            # Rebuild KV from the same prefix on the next pass. Noise is indexed by b.
            vae.model.clear_cache()
            vae.model._feat_map = before_decode
            continue
        if directed and settings.lookahead:
            count = controller.log[-1].get("forecast",{}).get("preview",0)
            if count:
                speculate(r, texts["base"], seed, [*history,z], vae, decode, b, count, p, settings.recent_blocks)
        if view_trace is not None:
            view_trace.commit(b, admission["view_trace"], samples)
        if material_trace is not None:
            material_trace.commit(b, admission["material"])
        if local_trace is not None:
            local_trace.commit(b, admission["local_flow"])
        if scene is not None:
            scene.anchor(b, z)
        history.append(z)
        history = history[:1] + history[-5:] if len(history) > 6 else history
        torch.save(z.cpu().clone(), p / "latent.pt")
        tail = (tail + [x])[-2:]
        remember(b, x)
        if tools:
            metrics = {}
            if alpha is None:
                alpha = np.rint(255 * masks(rgb, category)).astype(np.uint8)
            if b <= 3 and "refresh" in tools:
                tools["refresh"].anchor(b, z)
            for tool in tools.values():
                tool.observe(b, rgb, alpha, metrics)
            (p / "metrics.json").write_text(json.dumps(metrics), encoding="utf8")
        print("block", b, round(time.monotonic() - begin, 1), key, events, flush=True)
        b += 1
