"""Small numeric image language. AST interpretation, no Python eval or exec."""

import ast
import operator

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
FUNCS = {"clip": 1, "abs": 1, "ramp": 1, "sin": 1, "cos": 1, "min": 2, "max": 2}
FEEDBACK = {"fmed", "fhigh", "spread", "shade", "legred", "legc", "bad"}
MEMORY = {"coat", "fiber", "tuft", "ridge", "flat", "glow", "amber", "gold", "loss"}


def parse(program, available):
    if type(program) != str or len(program) > (
        2500 if program.strip().startswith(("surface:", "memory:")) else 1500
    ):
        raise ValueError("Expected a short pixel program")
    program = program.strip()
    if program.startswith("retime:"):
        if available or program != "retime:reverse":
            raise ValueError("Only an unanchored opening may use retime:reverse")
        return (), None
    tone = program.startswith("tone:")
    category = None
    memory = program.startswith("memory:")
    if memory and available < 1:
        raise ValueError("Memory needs committed history")
    field = program.startswith(("field:", "layers:", "scenery:"))
    scenery = program.startswith("scenery:")
    if field or memory or program.startswith("surface:"):
        _, category, program = program.split(":", 2)
        if not 1 <= len(category) <= 32 or not category.replace(" ", "").isalpha():
            raise ValueError("Invalid category")
    try:
        node = ast.parse(program.removeprefix("tone:").strip(), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Malformed expression") from exc
    if not isinstance(node, ast.Tuple) or len(node.elts) not in (
        (4, 5, 6, 8) if scenery else (4,)
    ):
        raise ValueError("Expected four bounded expressions")
    if scenery:
        width = node.elts[3]
        if not (
            isinstance(width, ast.Constant)
            and type(width.value) in (int, float)
            and 10 <= width.value <= 64
        ):
            raise ValueError("Scenery needs a constant feather width from 10 to 64")
        if len(node.elts) >= 5:
            pan = ast.literal_eval(node.elts[4])
            if type(pan) not in (float, int) or not -24 <= pan <= 24:
                raise ValueError("Optional scenery pan must be a number from -24 to 24")
        if len(node.elts) >= 6:
            for delta in node.elts[6:]:
                value = ast.literal_eval(delta)
                if type(value) not in (float, int) or not -16 <= value <= 16:
                    raise ValueError("Subject offsets must be constants from -16 to 16")
            edge = ast.literal_eval(node.elts[5])
            if type(edge) is not int or edge not in (0, 1):
                raise ValueError("Scenery edge mode is 0 (fixed) or 1 (tangential)")
    count = sum(1 for _ in ast.walk(node))
    limit = 480 if field or tone else (950 if category else 160)
    if count > limit:
        raise ValueError(
            f"Program uses {count} AST nodes, maximum {limit}. Simplify the expressions."
        )
    src = 0 if tone or category else ast.literal_eval(node.elts[-1])
    if type(src) != int or src not in (0, 1, 2, -1) or abs(src) > available:
        raise ValueError("Invalid source offset")

    def valid(n):
        if isinstance(n, ast.Name):
            return (
                n.id in ("x", "y", "t")
                or (tone and n.id in ("r", "g", "b", "l", "c"))
                or (field and n.id in ("u", "v"))
                or (memory and n.id in MEMORY)
                or (
                    category is not None
                    and not field
                    and (n.id in ("l", "a", "b", "c", "u", "v") or n.id in FEEDBACK)
                )
            )
        if isinstance(n, ast.Constant):
            return type(n.value) in (float, int) and abs(n.value) <= 10000
        if isinstance(n, ast.UnaryOp):
            return isinstance(n.op, (ast.UAdd, ast.USub)) and valid(n.operand)
        if isinstance(n, ast.BinOp):
            return type(n.op) in BINARY and valid(n.left) and valid(n.right)
        return (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and not n.keywords
            and len(n.args) == FUNCS.get(n.func.id)
            and all(valid(c) for c in n.args)
        )

    if tone or category:
        if (
            category
            and available == 0
            and any(
                isinstance(n, ast.Name) and n.id in FEEDBACK for n in ast.walk(node)
            )
        ):
            raise ValueError("Material feedback requires a previous block")
        if not all(valid(e) for e in node.elts):
            raise ValueError("Unsupported tone operation")
        return node.elts, category
    if not all(valid(e) for e in node.elts[:3]):
        raise ValueError(
            "Unsupported pixel operation. Use only x, y, t and the listed functions. No assignment, u, v, powers or comparisons."
        )
    used = {n.id for e in node.elts[:2] for n in ast.walk(e) if isinstance(n, ast.Name)}
    if not {"x", "y"} <= used:
        raise ValueError(
            "Degenerate warp. Preserve x and y in the first two expressions. Use x plus a displacement, y, opacity, 0."
        )
    return node.elts[:3], src


def apply(
    program,
    frames,
    history,
    *,
    subject_masks=None,
    previous_masks=None,
    memory=None,
    warp_stats=None,
    phase_stats=None,
    _window=None,
):
    import cv2
    import numpy as np

    if program.strip().startswith("@"):
        from .temporal import schedule

        rows = schedule(program, len(frames))
        out = frames
        for first, last, body in rows:
            if body.startswith("@"):
                raise ValueError("Nested temporal programs are not supported")
            previous = out
            out = apply(
                body,
                previous,
                history,
                subject_masks=subject_masks,
                previous_masks=previous_masks,
                _window=(first, last),
            )
            if phase_stats is not None:
                sl = slice(first - 1, last)
                delta = np.abs(out[sl].astype(np.float32) - previous[sl])
                phase_stats.append(
                    {
                        "first": first,
                        "last": last,
                        "mae": delta.mean(axis=(1, 2, 3)).tolist(),
                    }
                )
        return out
    exprs, src = parse(program, len(history))
    if program.strip() == "retime:reverse":
        return frames[::-1].copy()
    layered = program.strip().startswith("layers:")
    scenery = program.strip().startswith("scenery:")
    field = layered or scenery or program.strip().startswith("field:")
    surface = isinstance(src, str) and not field
    recalled = program.strip().startswith("memory:")
    if recalled and memory is None:
        raise ValueError("Supply an early coat reference for a memory program")
    if surface or field:
        from .subject import masks
        from .surface import context, correct

        if subject_masks is None:
            subject_masks = masks(frames, src)
        if subject_masks.shape != frames.shape[:3]:
            raise ValueError("Expected one subject probability map per frame")
    if field:
        from .field import boxes, coordinates, layers, warp

        trajectory = boxes(subject_masks)
        if scenery:
            from .scenery import reconstruct, velocity

            flows = []
            tangent = len(exprs) >= 6 and ast.literal_eval(exprs[5]) == 1
    count, h, w, _ = frames.shape
    y, x = np.ogrid[0:h, 0:w]
    env = {
        "x": x.astype("float32") / max(w - 1, 1),
        "y": y.astype("float32") / max(h - 1, 1),
    }
    if (
        recalled
        or surface
        and any(
            isinstance(n, ast.Name) and n.id in FEEDBACK
            for e in exprs
            for n in ast.walk(e)
        )
    ):
        from .surface import feedback

        if not history:
            raise ValueError("Material feedback requires a previous block")
        past = history[-1]
        if previous_masks is None:
            previous_masks = masks(past, src)
        if previous_masks.shape != past.shape[:3]:
            raise ValueError("Expected masks matching the previous block")
        env.update(feedback(past, previous_masks))
        if recalled:
            memory.begin(past, previous_masks)

    def clip(v):
        return np.clip(v, 0, 1)

    ops = {
        "clip": clip,
        "abs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "min": np.minimum,
        "max": np.maximum,
        "ramp": lambda a: clip(a) * clip(a) * (3 - 2 * clip(a)),
    }

    def val(n):
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.UnaryOp):
            return (-1 if isinstance(n.op, ast.USub) else 1) * val(n.operand)
        if isinstance(n, ast.BinOp):
            return BINARY[type(n.op)](val(n.left), val(n.right))
        return ops[n.func.id](*(val(q) for q in n.args))

    out = frames.copy()
    for j, img in enumerate(frames):
        if _window and not _window[0] <= j + 1 <= _window[1]:
            continue
        t = j / max(1, count - 1)
        env["t"] = t
        if field:
            env.update(coordinates(trajectory[j], env["x"], env["y"], h, w))
        if surface:
            ctx = context(img, subject_masks[j])
            if ctx is None:
                if recalled:
                    memory.reset()
                continue
            env.update(ctx)
            if recalled:
                env.update(memory.fields(img, subject_masks[j], ctx))
        if src is None:
            rgb = img.astype("float32") / 255
            r, g, b = np.moveaxis(rgb, -1, 0)
            env.update(
                r=r,
                g=g,
                b=b,
                l=0.2126 * r + 0.7152 * g + 0.0722 * b,
                c=np.ptp(rgb, axis=2),
            )
        with np.errstate(all="raise"):
            fields = [np.broadcast_to(val(e), (h, w)).astype("float32") for e in exprs]
        if any(not np.isfinite(q).all() or np.max(np.abs(q)) > 1e5 for q in fields):
            raise ValueError("Nonfinite or excessive field")
        if scenery:
            flows.append(velocity(img, subject_masks[j], fields, env, tangent))
            continue
        if field:
            out[j] = (
                layers(img, subject_masks[j], fields, env)
                if layered
                else warp(img, fields, env)
            )
            continue
        if surface:
            out[j] = correct(img, subject_masks[j], ctx, fields)
            continue
        if src is None:
            alpha = clip(fields[3])[..., None]
            target = clip(np.stack(fields[:3], axis=-1))
            out[j] = np.rint(255 * (rgb + alpha * (target - rgb))).astype("uint8")
            continue
        u, v, a = fields
        if min(w, h) > 1 and (np.ptp(u) < 1e-4 or np.ptp(v) < 1e-4):
            raise ValueError("Warp collapses an entire spatial dimension")
        ref = img
        if src:
            block = history[-abs(src)]
            ref = block[-1 if src < 0 else round(t * (len(block) - 1))]
        sample = cv2.remap(
            ref,
            u * (w - 1),
            v * (h - 1),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        alpha = clip(a)[..., None]
        out[j] = np.rint(alpha * sample + (1 - alpha) * img).astype("uint8")
    if scenery:
        return reconstruct(
            frames,
            flows,
            warp_stats,
            ast.literal_eval(exprs[4]) if len(exprs) >= 5 else 0,
        )
    return out
