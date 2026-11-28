"""ForgeAI — S1 Intake Interviewer.

Reads the user's brief and document summaries, then produces a structured
Requirements object. Supports both interactive mode (up to 5 questions)
and auto mode (unattended, records inferred_fields with rationales).
"""

import sys
from typing import Dict, List

from forgeai.gateway import call_llm_json
from forgeai.schemas import Chunk, Requirements
from forgeai.tools import get_tool_descriptions


def _summarize_docs(chunks: List[Chunk], max_files: int = 12) -> str:
    """Create a concise summary of unique source files from chunks."""
    seen: Dict[str, List[str]] = {}
    for c in chunks:
        if c.source_file not in seen:
            seen[c.source_file] = []
        if len(seen[c.source_file]) < 2:
            seen[c.source_file].append(c.text[:200].replace("\n", " "))

    lines = []
    for fname, snippets in list(seen.items())[:max_files]:
        joined = " ... ".join(snippets)
        lines.append(f"- {fname}: {joined}")
    return "\n".join(lines) if lines else "(no document previews available)"


def _parse_requirements(raw: dict, brief: str, auto: bool) -> Requirements:
    if not isinstance(raw, dict) or ("error" in raw and "scope" not in raw):
        return Requirements(
            scope=brief.strip() or "General document Q&A assistant",
            audience="End users",
            tone="professional",
            must_answer_topics=[brief.strip()[:120]] if brief.strip() else [],
            must_refuse_topics=["Topics not covered in the provided documents"],
            tools_needed=[],
            additional_notes="Fallback requirements used because LLM response could not be parsed.",
            inferred_fields={"scope": "Fallback from brief"} if auto else {},
        )

    def _as_list(val) -> List[str]:
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        if isinstance(val, str) and val.strip():
            return [val.strip()]
        return []

    inferred = raw.get("inferred_fields")
    if not isinstance(inferred, dict):
        inferred = {}
    inferred_clean = {str(k): str(v) for k, v in inferred.items()}

    return Requirements(
        scope=str(raw.get("scope") or brief).strip(),
        audience=str(raw.get("audience") or "General users").strip(),
        tone=str(raw.get("tone") or "professional").strip(),
        must_answer_topics=_as_list(raw.get("must_answer_topics")),
        must_refuse_topics=_as_list(raw.get("must_refuse_topics")),
        tools_needed=_as_list(raw.get("tools_needed")),
        additional_notes=str(raw.get("additional_notes") or "").strip(),
        inferred_fields=inferred_clean,
    )


def _generate_questions(brief: str, doc_summary: str) -> List[str]:
    prompt = (
        f"You are an intake interviewer for an AI agent factory.\n"
        f"Read the brief and document previews below, and generate at most 5 concise "
        f"clarifying questions to determine scope, audience, tone, must-answer topics, "
        f"and must-refuse topics.\n\n"
        f"BRIEF:\n{brief}\n\n"
        f"DOCUMENT PREVIEWS:\n{doc_summary}\n\n"
        f"Return ONLY valid JSON: {{\"questions\": [\"q1\", \"q2\", ...]}} (max 5 questions)."
    )
    res = call_llm_json(prompt, temperature=0.0)
    qs = res.get("questions", [])
    if isinstance(qs, list):
        return [str(q).strip() for q in qs if str(q).strip()][:5]
    return []


def run_interview(brief: str, chunks: List[Chunk], mode: str = "auto") -> Requirements:
    """Run intake interview. auto = infer everything, interactive = ask user."""
    doc_summary = _summarize_docs(chunks)
    tools_desc = "\n".join(
        f"- {t['name']}: {t['description']}" for t in get_tool_descriptions()
    )

    qa_transcript = ""
    effective_mode = mode
    if mode == "interactive":
        if not sys.stdin or not sys.stdin.isatty():
            print(
                "[INTERVIEWER] No interactive TTY detected; falling back to auto mode.",
                file=sys.stderr,
            )
            effective_mode = "auto"
        else:
            questions = _generate_questions(brief, doc_summary)
            answers = []
            for idx, q in enumerate(questions[:5], start=1):
                try:
                    print(f"\n[Q{idx}/{len(questions[:5])}] {q}")
                    ans = input("> ").strip()
                except EOFError:
                    effective_mode = "auto"
                    break
                answers.append(f"Q: {q}\nA: {ans or '(no preference)'}")
            qa_transcript = "\n".join(answers)

    auto_clause = (
        'Because this is AUTO mode, include "inferred_fields": {"scope": "rationale", '
        '"audience": "rationale", "tone": "rationale", "must_answer_topics": "rationale", '
        '"must_refuse_topics": "rationale", "tools_needed": "rationale"}.\n'
        if effective_mode == "auto"
        else ""
    )
    qa_section = f"\nINTERVIEW Q&A:\n{qa_transcript}\n" if qa_transcript else ""

    prompt = (
        f"You are an Intake Interviewer AI. Produce a structured requirements specification "
        f"for an agent based ONLY on the brief, document previews, and any Q&A.\n\n"
        f"BRIEF:\n{brief}\n\n"
        f"DOCUMENT PREVIEWS:\n{doc_summary}\n"
        f"{qa_section}\n"
        f"AVAILABLE TOOLS (select ONLY if clearly required by the brief & documents):\n"
        f"{tools_desc}\n\n"
        f"RULES:\n"
        f"1. Infer must_answer_topics from what the brief asks AND what appears in documents.\n"
        f"2. must_refuse_topics should list topics outside the documents or explicitly out of scope.\n"
        f"3. Be conservative with tools_needed: an HR policy agent does NOT need weather. "
        f"Only pick tools from [calculator, csv_lookup, current_date, weather] when clearly justified.\n"
        f"{auto_clause}"
        f"Return ONLY valid JSON with keys: scope (str), audience (str), tone (str), "
        f"must_answer_topics (list[str]), must_refuse_topics (list[str]), "
        f"tools_needed (list[str]), additional_notes (str), inferred_fields (dict)."
    )

    raw = call_llm_json(prompt, temperature=0.0)
    return _parse_requirements(raw, brief, auto=(effective_mode == "auto"))
