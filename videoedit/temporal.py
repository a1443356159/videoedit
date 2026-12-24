"""Frame indices are local to the decoded block, inclusive and one-based."""

import re


def observation(previous, step, count, limit):
    """New branches, revisions and S3 always receive the complete sequence."""
    scan = [1]
    if step == 2 and previous.get("action") == "continue":
        scan = previous.get("forecast", {}).get("scan", [1])
    return sample(scan, count, limit)


def sample(scan, count, limit):
    """A stride plus optional dense intervals. Always include both endpoints."""
    if (
        not isinstance(scan, list)
        or not 1 <= len(scan) <= 7
        or type(scan[0]) is not int
        or not 1 <= scan[0] <= limit
    ):
        raise ValueError("scan needs an allowed stride and up to six dense windows")
    indices = {1, count, *range(1, count + 1, scan[0])}
    for pair in scan[1:]:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(k) is not int for k in pair)
            or not 1 <= pair[0] <= pair[1] <= count
            or pair[1] - pair[0] >= 6
        ):
            raise ValueError("Each scan interval must span 1–6 actual RGB frames")
        indices.update(range(pair[0], pair[1] + 1))
    return sorted(indices)


def schedule(code, count, limit=6):
    """Parse only the temporal envelope. Each body uses the existing pixel DSL."""
    if not limit or len(code) > 6000:
        raise ValueError("Segmented programs unavailable or too long")
    rows = []
    for part in code.strip().split(";"):
        m = re.fullmatch(r"@([1-9]\d*)-([1-9]\d*):(.+)", part.strip())
        if not m or len(rows) >= 12:
            raise ValueError("Expected at most 12 @start-end:program actions")
        a, b = int(m[1]), int(m[2])
        body = m[3].strip()
        kind = body.split(":", 1)[0] if ":" in body else "geometry"
        if kind not in {"geometry", "tone", "field", "layers", "surface"}:
            raise ValueError("This tool requires a whole block")
        if not 1 <= a <= b <= count or b - a >= limit:
            raise ValueError("Window outside the block or over the configured span")
        rows.append((a, b, body))
    return rows
