"""Strict validation for untrusted JSON responses. No executable model output."""

import re

SCORES = ("visual", "identity", "physics", "motion", "task")
SF_CAPS = {
    "history_policy": True,
    "reseed": True,
    "directives": True,
    "steps": [1, 2, 3],
    "total_steps": 4,
    "penultimate": 3,
}


def instruction(role, info):
    if role == "plan" and info.get("compact_trial"):
        return f"""Controlled test. The original is kept. Propose one candidate, even if uncertain. Output a SINGLE FLAT JSON object with exactly six keys. No arrays, markdown or nesting.
"diagnosis" is one short string citing the first framing or motion risk.
"state" is one short string naming what should be preserved.
"start" is an integer rollback block before the risk between 1 and {info["blocks"]}.
"last" is the final block of the intervention, an integer from start to {info["blocks"]}.
"prompt" is the complete visual description for that interval, including motion and camera.
"program" is your own short string with four expressions separated by commas. It will apply to each block from start through last on step {info["require_step"]}. It must gently reframe the picture over time. The first expression is the horizontal source coordinate, second the vertical source coordinate, third the opacity from 0 to 1, fourth must be 0 for this frame. The first expression MUST contain x, the second MUST contain y. NEVER output constants or just t for the first two coordinates. Keep a one-to-one mapping. For example an allowed small time-varying reframe can have the form "x + 0.012*ramp(t)*ramp((1-x)/0.08), y, 1, 0". Choose the actual magnitudes and direction yourself. State the original and return directions correctly, tracking which side is the head. The only variables are x,y,t. They are the full-frame horizontal and vertical coordinate and time within a block, all in [0,1]. Use decimal numbers, parentheses, + - * /, ramp(z) for smooth 0 to 1. Positive x points right. To shift the subject left when approaching the right edge, add a small positive offset to x. To shift right, subtract. Taper near edges. Use actual visible geometry. Keep the same seed. Write valid JSON."""

    if role == "review":
        return """Return {"ratings":[{"alias":"A","visual":4,"identity":4,"physics":4,"motion":4,"task":4,"major":[],"evidence":"cite specific blocks"}],"best":"A","decision":"accept","reason":"why"}. Rate every alias once. major is a list of strings describing serious violations, not minor flaws. decision is accept, retry or uncertain. On retry or uncertain, best is still your preferred candidate. A pass requires all five scores at least 4 and no major issues."""
    out = """Return {"diagnosis":"evidence and uncertainty","state":"invariants and action progress","action":"repair","branches":[{"id":"new_take","start":3,"seed":42,"directives":[{"first":3,"last":4,"prompt":"complete render description"}],"edits":[]}]}.
action is keep (empty branches) or repair (1 to 5 alternatives). This is a format example only. Blocks indexed from 1 through blocks inclusive. Every branch starts from the same input and regenerates ALL blocks from start to the end. Omit seed to keep each block's current noise. Preserve current_schedule captions unless overriding them. Previous pixel edits at or after start are discarded. Use a different seed only for resampling. Omit directives when unnecessary. They replace the prompt on disjoint inclusive ranges. Each branch must actually change something. Use only declared capabilities. IDs are distinct short ASCII names."""
    if not info.get("focus"):
        out += """
If temporal sampling hides an important distinction, request evidence once instead of guessing. Return only {"action":"inspect","reason":"specific uncertainty","focus":[3,4],"crop":[0.1,0.2,0.6,0.9]}. Choose 1 to 4 block numbers. Optional crop is normalized x1,y1,x2,y2 on the full frame."""
    if info["capabilities"].get("steps"):
        if "penultimate" in info["capabilities"]:
            out += f"\nThe penultimate clean prediction is step {info['capabilities']['penultimate']}. The final pass is reserved for diffusion."
        demo_step = info["capabilities"].get("penultimate", info["capabilities"]["steps"][0])
        out += """
Pixel edits are optional. Each edit is {"block":3,"step":2,"program":"x - 0.04*t, y, 1, 0"}. One per block and step. To apply the same rule repeatedly, an edit may add "through":8 and optionally "every":2. Use inclusive bounds. Re-assess the coordinates if the subject moves. The string is a four-expression Python tuple evaluated on each pixel. Write the four comma-separated values as source horizontal coordinate, source vertical coordinate, alpha, source offset. The only variables you can read are x, y and t. Do not use u or v. The example demonstrates syntax only. Choose the direction, magnitude and timing for this subject. Source offset is an integer literal 0 (current predicted frame), 1 or 2 (same relative frame in the previous or second previous block), or -1 (last frame of previous block). x,y and local time t in [0,1], positive right and down, inverse mapping, reflected edges. Syntax + - * /, numbers, parentheses, functions ramp(value) smooth 0..1, clip(value), abs(value), min(a,b), max(a,b), sin(value), cos(value). No statements or imports. For a subject near the right edge, sample farther right (x plus a small positive displacement) to move it left. To move a subject right, subtract a displacement from x. Use soft boundaries, preserve contact, taper toward frame edges. No duplicate block/step. Previous blocks are needed for nonzero offsets. Do not mirror the whole scene or freeze the subject.""".replace(
            '"step":2', f'"step":{demo_step}'
        )
    if "require_step" in info:
        out += f"""
This is a controlled branch experiment. Keep the original automatically as the control. For this request return action repair with one independent test branch using at least one pixel program on step {info["require_step"]}. Include only that step. The caller will evaluate it blind before any acceptance. If you doubt a benefit, record that uncertainty in diagnosis. Only use x,y,t inside programs. Never write u or v."""
    return out


def require(cond, message):
    if not cond:
        raise ValueError(message)


def fields(v, required, optional=()):
    require(
        type(v) == dict and set(required) <= v.keys() <= set(required) | set(optional),
        f"Expected {required}, optional {optional}",
    )


def string(v):
    return isinstance(v, str) and 0 < len(v.strip()) <= 12000


def index(i, lo, hi):
    return type(i) is int and lo <= i <= hi


def check_crop(c):
    require(
        isinstance(c, (list, tuple))
        and len(c) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in c)
        and c[0] < c[2]
        and c[1] < c[3],
        "Invalid normalized crop x1 y1 x2 y2",
    )


def check_plan(plan, task):
    fields(plan, ["diagnosis", "state", "action", "branches"])
    require(string(plan["diagnosis"]) and string(plan["state"]), "Need diagnosis and state")
    items = plan["branches"]
    require(
        type(items) == list
        and len(items) <= 5
        and plan["action"] == ("repair" if items else "keep"),
        "Invalid action or branches",
    )
    caps = task.get("capabilities", SF_CAPS)
    seen = set()
    for br in items:
        fields(br, ["id", "start"], ["seed", "directives", "edits", "history"])
        key = br["id"]
        require(
            string(key)
            and re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,39}", key)
            and key not in seen
            and key != "baseline",
            "Duplicate or unsafe branch ID",
        )
        seen.add(key)
        lo, hi = br["start"], task["blocks"]
        require(index(lo, 1, hi), "Invalid rollback block")
        if "history" in br:
            from .retention import check

            require(
                lo >= 4 and caps.get("history_policy"), "Unsupported history policy or short prefix"
            )
            check(br["history"])
        if "seed" in br:
            require(
                caps.get("reseed") and index(br["seed"], 0, 2**31 - 1),
                "Seed unsupported or invalid",
            )
        ds, es = br.get("directives", []), br.get("edits", [])
        previous = task.get("current_schedule") or [{"last": hi, "seed": task["seed"]}]
        changed = "seed" in br and any(
            p["last"] >= lo and br["seed"] != p["seed"] for p in previous
        )
        require(
            isinstance(ds, list)
            and isinstance(es, list)
            and (ds or es or changed or "history" in br),
            "Empty or invalid branch",
        )
        occupied = set()
        for d in ds:
            fields(d, ["first", "last", "prompt"])
            require(
                caps.get("directives")
                and index(d["first"], lo, hi)
                and index(d["last"], d["first"], hi)
                and string(d["prompt"]),
                "Invalid directive",
            )
            period = set(range(d["first"], d["last"] + 1))
            require(not occupied & period, "Overlapping directives")
            occupied.update(period)
        used = set()
        for edit in es:
            from .pixels import parse

            fields(edit, ["block", "step", "program"], ["through", "every"])
            b, j = edit["block"], edit["step"]
            require(
                index(b, lo, hi)
                and type(j) == int
                and j in caps.get("steps", [])
                and (b, j) not in used,
                "Invalid edit target",
            )
            end, every = edit.get("through", b), edit.get("every", 1)
            require(index(end, b, hi) and index(every, 1, end - b + 1), "Invalid repeat range")
            targets = {(k, j) for k in range(b, end + 1, every)}
            require(not (used & targets), "Duplicate edit target")
            used.update(targets)
            parse(edit["program"], b - 1)
            if edit["program"].strip().startswith("memory:"):
                require(b >= 4, "Need three completed anchor blocks")
    return plan


def expand(branch):
    expanded = []
    for e in branch.get("edits", []):
        for b in range(e["block"], e.get("through", e["block"]) + 1, e.get("every", 1)):
            expanded.append({"block": b, "step": e["step"], "program": e["program"]})
    return dict(branch, edits=expanded)


def check_review(review, aliases):
    fields(review, ["ratings", "best", "decision", "reason"])
    require(
        review["decision"] in ("accept", "retry", "uncertain") and string(review["reason"]),
        "Invalid review",
    )
    require(isinstance(review["ratings"], list), "Expected ratings")
    by_id = {}
    for item in review["ratings"]:
        fields(item, ["alias", "evidence", "major", *SCORES])
        label = item["alias"]
        require(
            label in aliases and label not in by_id and string(item["evidence"]),
            "Missing or duplicate rating",
        )
        require(all(index(item[k], 0, 5) for k in SCORES), "Invalid scores")
        require(type(item["major"]) == list and all(map(string, item["major"])), "Invalid issues")
        by_id[label] = item
    require(set(by_id) == set(aliases) and review["best"] in by_id, "Missing candidate")
    best = by_id[review["best"]]
    if review["decision"] == "accept":
        require(
            not best["major"] and min(best[k] for k in SCORES) >= 4,
            "Best did not pass quality gates",
        )
    return review


def validate(response, packet):
    info = packet["input"]
    if (
        packet["role"] == "plan"
        and not info.get("focus")
        and "require_step" not in info
        and isinstance(response, dict)
        and response.get("action") == "inspect"
    ):
        fields(response, ["action", "reason", "focus"], ["crop"])
        focus = response["focus"]
        require(
            string(response["reason"])
            and type(focus) == list
            and 1 <= len(focus) <= 4
            and all(index(i, 1, info["blocks"]) for i in focus)
            and len(set(focus)) == len(focus),
            "Expected 1 to 4 distinct blocks",
        )
        if "crop" in response:
            check_crop(response["crop"])
        return response
    if packet["role"] == "review":
        return check_review(response, info["candidates"])
    if info.get("compact_trial") and isinstance(response, dict) and "branches" not in response:
        fields(response, ["diagnosis", "state", "start", "last", "prompt", "program"])
        from .pixels import parse

        _, source = parse(response["program"], 0)
        require(source == 0, "Expected current frame only")
        directive = {
            "first": response["start"],
            "last": response["last"],
            "prompt": response["prompt"],
        }
        edit = {
            "block": response["start"],
            "through": response["last"],
            "step": info["require_step"],
            "program": response["program"],
        }
        branch = {
            "id": "trial",
            "start": response["start"],
            "directives": [directive],
            "edits": [edit],
        }
        response = {
            "action": "repair",
            "diagnosis": response["diagnosis"],
            "state": response["state"],
            "branches": [branch],
        }
    check_plan(response, info)
    if "require_step" in info:
        step = info["require_step"]
        branches = response["branches"]
        require(
            len(branches) == 1
            and branches[0].get("edits")
            and all(e["step"] == step for e in branches[0]["edits"]),
            f"Controlled trial needs one branch with pixel edits at step {step}.",
        )
    return response
