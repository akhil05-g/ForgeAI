"""ForgeAI — CLI Entry Point.

Commands:
- build:    Run the full factory pipeline on a brief + document folder
- chat:     Interactive chat with a generated agent
- evaluate: Re-run evaluation on an existing run directory
- report:   Display or regenerate the run report
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

from forgeai import loader, pipeline, scribe, teacher
from forgeai.helper import HelperRuntime
from forgeai.schemas import AgentDefinition, Chunk, EvalCase, RunReport


def _load_chunks_from_run(run_dir: Path) -> List[Chunk]:
    chunks_file = run_dir / "chunks.jsonl"
    if chunks_file.exists():
        chunks: List[Chunk] = []
        for line in chunks_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunks.append(Chunk.model_validate_json(line))
        return chunks

    meta_file = run_dir / "meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        doc_dir = meta.get("doc_dir")
        if doc_dir:
            chunks, _ = loader.load_documents(doc_dir)
            return chunks
    return []


def _cmd_build(args: argparse.Namespace) -> int:
    if args.brief_file:
        bp = Path(args.brief_file)
        if not bp.exists():
            print(f"Error: Brief file not found: {bp}", file=sys.stderr)
            return 20
        brief_text = bp.read_text(encoding="utf-8")
    elif args.brief:
        brief_text = args.brief
    else:
        print("Error: Provide --brief or --brief-file", file=sys.stderr)
        return 20

    report, run_dir = pipeline.run_pipeline(
        brief_text=brief_text,
        doc_dir=args.documents,
        mode=args.mode,
        max_rounds=args.max_rounds,
    )
    print(f"\nForgeAI Run Complete: {run_dir}")
    print(f"Exit Code : {report.exit_code} ({report.exit_reason})")
    print(f"Final Score: {report.final_score * 100:.1f}%")
    print(f"Report    : {run_dir / 'report.md'}")
    return report.exit_code


def _cmd_chat(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    agent_file = run_dir / "agent_definition.json"
    if not agent_file.exists():
        print(f"Error: agent_definition.json not found in {run_dir}", file=sys.stderr)
        return 1

    agent_def = AgentDefinition.model_validate_json(
        agent_file.read_text(encoding="utf-8")
    )
    chunks = _load_chunks_from_run(run_dir)
    if not chunks:
        print(f"Error: No document chunks found in {run_dir}", file=sys.stderr)
        return 1

    runtime = HelperRuntime(agent_def, chunks)
    print(f"Loaded agent '{agent_def.name}' (v{agent_def.version}). Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break

        resp = runtime.answer(q)
        if resp.response_type == "refusal" and resp.refusal:
            print(f"\n[REFUSED ({resp.refusal.reason})] {resp.refusal.explanation}\n")
        elif resp.grounded_answer:
            ga = resp.grounded_answer
            print(f"\nAgent> {ga.answer}")
            if ga.citations:
                cites = ", ".join(f"{c.chunk_id}" for c in ga.citations)
                print(f"  Citations: [{cites}] | Confidence: {ga.confidence:.2f}")
            print()
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    agent_file = run_dir / "agent_definition.json"
    eval_file = run_dir / "eval_set.jsonl"
    if not agent_file.exists() or not eval_file.exists():
        print(f"Error: Missing agent_definition.json or eval_set.jsonl in {run_dir}", file=sys.stderr)
        return 1

    agent_def = AgentDefinition.model_validate_json(agent_file.read_text(encoding="utf-8"))
    cases = [
        EvalCase.model_validate_json(line)
        for line in eval_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks = _load_chunks_from_run(run_dir)
    helper = HelperRuntime(agent_def, chunks)
    sc = teacher.evaluate(cases, helper, chunks, round_num=agent_def.version)
    print(f"Score: {sc.passed}/{sc.total} ({sc.score * 100:.1f}%)")
    if sc.by_category:
        print(f"Failures by category: {sc.by_category}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    md_file = run_dir / "report.md"
    json_file = run_dir / "report.json"

    if json_file.exists():
        rr = RunReport.model_validate_json(json_file.read_text(encoding="utf-8"))
        md = scribe.generate_report(rr, str(run_dir))
        print(md)
        return 0
    if md_file.exists():
        print(md_file.read_text(encoding="utf-8"))
        return 0

    print(f"Error: No report.json or report.md found in {run_dir}", file=sys.stderr)
    return 1


def main() -> None:
    """Parse CLI args and dispatch to the right command."""
    parser = argparse.ArgumentParser(
        prog="forgeai",
        description="ForgeAI — The Agent Factory That Refuses To Bluff",
    )
    sub = parser.add_subparsers(dest="command")

    p_build = sub.add_parser("build", help="Build, test, and optimize an agent")
    p_build.add_argument("--brief", help="Brief text or path to brief file")
    p_build.add_argument("--brief-file", help="Path to brief text file")
    p_build.add_argument("--documents", required=True, help="Directory of source documents")
    p_build.add_argument("--mode", choices=["auto", "interactive"], default="auto")
    p_build.add_argument("--max-rounds", type=int, default=3)

    p_chat = sub.add_parser("chat", help="Chat with a generated agent")
    p_chat.add_argument("--run-dir", required=True, help="Path to runs/<run-id>/")

    p_eval = sub.add_parser("evaluate", help="Re-evaluate an existing agent")
    p_eval.add_argument("--run-dir", required=True, help="Path to runs/<run-id>/")

    p_report = sub.add_parser("report", help="View or regenerate a run report")
    p_report.add_argument("--run-dir", required=True, help="Path to runs/<run-id>/")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "build": _cmd_build,
        "chat": _cmd_chat,
        "evaluate": _cmd_evaluate,
        "report": _cmd_report,
    }
    code = dispatch[args.command](args)
    sys.exit(code)
