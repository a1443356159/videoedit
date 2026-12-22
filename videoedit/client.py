"""One stateless request per attempt. Nothing returned by the model is executed."""

import base64
import json
import os
import subprocess
import urllib.request
from pathlib import Path

from .contracts import validate
from .render import load, save


def parse_text(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    return json.loads(text)


def request(directory, packet, system, model, url, env, limit, timeout):
    parts = [{"type": "text", "text": json.dumps(packet["input"], ensure_ascii=False)}]
    for name in packet["images"]:
        if Path(name).name != name or not name.endswith(".jpg"):
            raise ValueError("Invalid panel name")
        path = directory / name
        if path.resolve().parent != directory.resolve():
            raise ValueError("Panel outside packet")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}})
    payload = {
        "model": model,
        "max_tokens": limit,
        "temperature": 0,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": parts}],
    }
    headers = {"Content-Type": "application/json"}
    if env:
        headers["Authorization"] = "Bearer " + os.environ[env]
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", json.dumps(payload).encode(), headers
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"]


def agent(
    directory,
    output,
    *,
    model=None,
    url=None,
    env=None,
    command=None,
    limit=2048,
    timeout=600,
    retries=1,
):
    directory, output = Path(directory).resolve(), Path(output)
    if output.exists() or output.resolve().is_relative_to(directory):
        raise ValueError("Use a fresh reply path outside the packet")
    if not 0 <= retries <= 5:
        raise ValueError("Allowed retries: 0..5")
    if not command and not (model and url):
        raise ValueError("Provide --model and --url, or --command")
    packet = json.loads(load(directory / "packet.json"))
    base = load(directory / "system.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    feedback = ""
    for attempt in range(retries + 1):
        system = base + feedback
        if command:
            # Trusted wrapper receives a packet path and system text on stdin.
            raw = subprocess.run(
                [*command, str(directory)],
                check=True,
                input=system,
                stdout=subprocess.PIPE,
                encoding="utf8",
                timeout=timeout,
            ).stdout
        else:
            raw = request(directory, packet, system, model, url, env, limit, timeout)
        if not isinstance(raw, str):
            raise TypeError("Expected assistant text")
        try:
            value = validate(parse_text(raw), packet)
        except (ValueError, TypeError, SyntaxError, ArithmeticError) as exc:
            save(
                output.with_suffix(f".attempt{attempt + 1}.json"), {"error": str(exc), "raw": raw}
            )
            if attempt == retries:
                raise
            feedback = "\nReturn valid JSON. Last validation error: " + str(exc)[:240]
        else:
            if packet["input"].get("compact_trial"):
                save(output.with_suffix(".source.json"), parse_text(raw))
            save(output, value)
            return value
