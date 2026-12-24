"""Command line entry point. Render separately with python -m videoedit.render."""

import argparse
import json
import sys
from pathlib import Path

from .contracts import validate
from .packets import packet
from .render import load, save


def main():
    from .generate import add_arguments, run_cli

    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    generation = cmds.add_parser("generate", help="direct diffusion from a single prompt")
    add_arguments(generation)
    generation.add_argument("--guarded", action="store_true", help="enable delayed review and rollback")
    generation.add_argument("--replan", action="store_true", help="choose history again before the restart block (implies --track)")
    generation.add_argument("--track", action="store_true", help="persistent risks and branch-specific replies")
    generation.add_argument("--hold", type=int, help="maximum unresolved lookahead in blocks")
    generation.add_argument("--retries", type=int, help="rollback budget, independent of depth")
    generation.add_argument("--rolling", action="store_true", help="plan scene, subject and camera across the forecast window")
    generation.add_argument("--forecast", type=int, default=0, help="forecast 1–8 future blocks")
    verify = cmds.add_parser("verify-generation", help="verify a directed run and its output")
    verify.add_argument("run", type=Path)
    verify.add_argument("--lineage", action="store_true", help="also check discarded branch journals")
    reply = cmds.add_parser("reply", help="send one director mailbox decision as JSON on stdin")
    reply.add_argument("packet", type=Path)
    reply.add_argument("--session", help="host-issued branch id for tracked mailbox replies")
    pack = cmds.add_parser("pack", help="build a standalone agent packet")
    pack.add_argument("dest", type=Path)
    pack.add_argument("runs", nargs="+", type=Path)
    pack.add_argument("--role", choices=["plan", "review"], default="plan")
    pack.add_argument("--focus", type=int, nargs="+", default=[])
    pack.add_argument("--width", type=int, default=224)
    pack.add_argument("--rows", type=int, default=5)
    pack.add_argument("--per", type=int, default=3)
    pack.add_argument("--state", type=Path)
    test = cmds.add_parser("validate")
    test.add_argument("packet", type=Path)
    test.add_argument("reply", type=Path)
    test.add_argument("--normalized", type=Path, help="write an expanded plan to a fresh file")
    pack.add_argument("--crop", type=float, nargs=4)
    pack.add_argument("--denoise", action="store_true")
    pack.add_argument("--require-step", type=int, help="controlled pixel ablation only")
    pack.add_argument("--compact-trial", action="store_true")
    pack.add_argument("--paired", action="store_true")
    ask = cmds.add_parser("agent", help="call a fresh agent")
    ask.add_argument("directory", type=Path)
    ask.add_argument("output", type=Path)
    ask.add_argument("--model")
    ask.add_argument("--url", help="OpenAI-compatible base URL including /v1")
    ask.add_argument("--env", help="name of the API key environment variable")
    ask.add_argument("--limit", type=int, default=2048)
    ask.add_argument("--timeout", type=int, default=600)
    ask.add_argument("--retries", type=int, default=1)
    ask.add_argument("--command", dest="wrapper", nargs=argparse.REMAINDER)
    file = cmds.add_parser("ingest")
    file.add_argument("movie")
    file.add_argument("dest")
    file.add_argument("--goal", required=True)
    file.add_argument("--span", type=int, default=12)
    out = cmds.add_parser("export")
    out.add_argument("path")
    out.add_argument("runs", nargs="+")
    gate = cmds.add_parser("decide")
    gate.add_argument("packet")
    gate.add_argument("replies", nargs="+")
    loop = cmds.add_parser("loop")
    loop.add_argument("root")
    loop.add_argument("parent")
    loop.add_argument("settings")
    metrics = cmds.add_parser(
        "audit", help="check every decoded frame for stalls and large changes"
    )
    metrics.add_argument("run")
    a = cli.parse_args()
    if a.command == "generate":
        if a.guarded:
            from .guard import run_guarded

            run_guarded(a)
        elif a.hold is not None or a.retries is not None or a.rolling or a.forecast or a.track or a.replan:
            cli.error("Use --guarded for hold, retries, track, replan and forecast or rolling")
        else:
            run_cli(a)
    elif a.command == "reply":
        from .generate import submit_reply

        submit_reply(a.packet, json.load(sys.stdin), session=a.session)
    elif a.command == "verify-generation":
        from .generation_protocol import verify_generation

        result=verify_generation(a.run)
        if a.lineage:
            from .guard import verify_lineage

            result["lineage"]=verify_lineage(a.run)
        print(json.dumps(result, indent=2))
    elif a.command == "pack":
        packet(
            a.runs,
            a.dest,
            a.role,
            a.focus,
            a.width,
            a.per,
            a.rows,
            json.loads(load(a.state)) if a.state else None,
            a.crop,
            a.denoise,
            a.require_step,
            a.compact_trial,
            a.paired,
        )
    elif a.command == "audit":
        from .audit import audit

        print(json.dumps(audit(a.run), indent=2))
    elif a.command == "agent":
        from .client import agent

        agent(
            a.directory,
            a.output,
            model=a.model,
            url=a.url,
            env=a.env,
            limit=a.limit,
            timeout=a.timeout,
            retries=a.retries,
            command=a.wrapper,
        )
    elif a.command == "export":
        from .media import export

        export(a.runs, a.path)
    elif a.command == "ingest":
        from .media import ingest

        ingest(a.movie, a.dest, a.goal, a.span)
    elif a.command == "decide":
        from .control import decide

        print(json.dumps(decide(a.packet, a.replies), indent=2))
    elif a.command == "loop":
        from .control import cycle

        print(json.dumps(cycle(a.root, a.parent, json.loads(load(a.settings))), indent=2))
    elif a.command == "validate":
        response = validate(json.loads(load(a.reply)), json.loads(load(a.packet / "packet.json")))
        if a.normalized:
            if a.normalized.exists() or a.normalized.resolve().is_relative_to(a.packet.resolve()):
                cli.error("Use a new path outside the packet")
            save(a.normalized, response)
        print("valid")


if __name__ == "__main__":
    main()
