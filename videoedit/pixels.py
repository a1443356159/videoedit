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


def parse(program, available):
    if type(program) != str or len(program) > 1500:
        raise ValueError("Expected a short pixel program")
    try:
        node = ast.parse(program.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Malformed expression") from exc
    if (
        not isinstance(node, ast.Tuple)
        or len(node.elts) != 4
        or sum(1 for _ in ast.walk(node)) > 160
    ):
        raise ValueError("Expected four bounded expressions")
    src = ast.literal_eval(node.elts[-1])
    if type(src) != int or src not in (0, 1, 2, -1) or abs(src) > available:
        raise ValueError("Invalid source offset")

    def valid(n):
        if isinstance(n, ast.Name):
            return n.id in ("x", "y", "t")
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


def apply(program, frames, history):
    import cv2
    import numpy as np

    exprs, src = parse(program, len(history))
    count, h, w, _ = frames.shape
    y, x = np.ogrid[0:h, 0:w]
    env = {"x": x.astype("float32") / max(w - 1, 1), "y": y.astype("float32") / max(h - 1, 1)}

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
        t = j / max(1, count - 1)
        env["t"] = t
        with np.errstate(all="raise"):
            u, v, a = [np.broadcast_to(val(e), (h, w)).astype("float32") for e in exprs]
        if any(not np.isfinite(q).all() or np.max(np.abs(q)) > 1e5 for q in (u, v, a)):
            raise ValueError("Nonfinite or excessive field")
        if min(w, h) > 1 and (np.ptp(u) < 1e-4 or np.ptp(v) < 1e-4):
            raise ValueError("Warp collapses an entire spatial dimension")
        ref = img
        if src:
            block = history[-abs(src)]
            ref = block[-1 if src < 0 else round(t * (len(block) - 1))]
        sample = cv2.remap(
            ref, u * (w - 1), v * (h - 1), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )
        alpha = clip(a)[..., None]
        out[j] = np.rint(alpha * sample + (1 - alpha) * img).astype("uint8")
    return out
