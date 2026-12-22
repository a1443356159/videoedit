"""Resolve noise and prompt inheritance by absolute block, including nested forks."""


def resolve(task, current, prior=None):
    timeline = []
    for b in range(1, task["blocks"] + 1):
        old = next((r for r in prior or [] if r["first"] <= b <= r["last"]), task)
        seed, prompt = old["seed"], old["prompt"]
        if b >= current["start"]:
            seed = current.get("seed", seed)
            for update in current.get("directives", []):
                if update["first"] <= b <= update["last"]:
                    prompt = update["prompt"]
                    break
        if timeline and (seed, prompt) == (timeline[-1]["seed"], timeline[-1]["prompt"]):
            timeline[-1]["last"] = b
        else:
            timeline.append({"first": b, "last": b, "seed": seed, "prompt": prompt})
    return timeline


def from_receipt(record):
    return record.get("timeline") or resolve(record["task"], record["branch"])
