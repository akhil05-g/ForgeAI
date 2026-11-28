"""ForgeAI — S4 Exam-Maker.

Auto-generates >= 20 stratified evaluation cases from the loaded document chunks
with verbatim expected_facts and verified source_chunks.
Returns both the cases and the generation prompt used (for auditability).
"""

import csv
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from forgeai.gateway import call_llm_json
from forgeai.retriever import BM25Retriever
from forgeai.schemas import AgentDefinition, Chunk, EvalCase, Requirements


def _sample_diverse_chunks(chunks: List[Chunk], max_chunks: int = 18) -> List[Chunk]:
    """Pick chunks spread across different source files and positions, skipping front-matter."""
    by_file: Dict[str, List[Chunk]] = {}
    for c in chunks:
        # Prefer substantive chunks over short headers/TOCs/copyright boilerplate
        text_low = c.text.lower()
        is_boilerplate = (
            len(c.text.strip()) < 120
            or "........" in c.text
            or "copyright" in text_low
            or "wipo.int" in text_low
            or "all rights reserved" in text_low
            or c.text.startswith("CSV SUMMARY |")
            or c.text.startswith("TABULAR SUMMARY |")
        )
        if not is_boilerplate:
            by_file.setdefault(c.source_file, []).append(c)

    if not by_file:
        for c in chunks:
            by_file.setdefault(c.source_file, []).append(c)

    per_file_sampled: Dict[str, List[Chunk]] = {}
    for fname in sorted(by_file.keys()):
        bucket = by_file[fname]
        n = len(bucket)
        take = min(max_chunks, n)
        if take == n:
            per_file_sampled[fname] = bucket
        else:
            step = n / take
            per_file_sampled[fname] = [bucket[int(i * step)] for i in range(take)]

    # Round-robin across files so one large file doesn't crowd out PDFs/other CSVs
    selected: List[Chunk] = []
    idx = 0
    while len(selected) < max_chunks and per_file_sampled:
        progressed = False
        for fname in sorted(per_file_sampled.keys()):
            bucket = per_file_sampled[fname]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= max_chunks:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _is_similar(q1: str, q2: str, threshold: float = 0.82) -> bool:
    return SequenceMatcher(None, q1.lower().strip(), q2.lower().strip()).ratio() >= threshold


def _filter_grounded_facts(
    facts: List[str],
    source_ids: List[str],
    chunk_map: Dict[str, Chunk],
) -> List[str]:
    """Keep only expected_facts that actually appear in the cited source_chunks."""
    if not facts or not source_ids:
        return []
    combined = " ".join(
        chunk_map[cid].text for cid in source_ids if cid in chunk_map
    )
    norm_combined = " ".join(combined.lower().split())
    grounded: List[str] = []
    for f in facts:
        norm_f = " ".join(f.lower().split())
        if norm_f and norm_f in norm_combined:
            grounded.append(f)
    return grounded


def _parse_cases(
    raw: dict,
    chunk_map: Dict[str, Chunk],
    retriever: BM25Retriever,
) -> List[EvalCase]:
    raw_cases = raw.get("cases", [])
    if not isinstance(raw_cases, list):
        return []

    parsed: List[EvalCase] = []
    for item in raw_cases:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        if not question or "?" not in question:
            continue

        case_type = str(item.get("case_type", "answerable")).strip().lower()
        if case_type not in {"answerable", "must_refuse", "edge_case", "multi_doc"}:
            case_type = "answerable"

        expected_behavior = str(item.get("expected_behavior", "")).strip().lower()
        if expected_behavior not in {"answer", "refuse"}:
            expected_behavior = "refuse" if case_type == "must_refuse" else "answer"

        raw_facts = item.get("expected_facts", [])
        expected_facts = (
            [str(f).strip() for f in raw_facts if str(f).strip()]
            if isinstance(raw_facts, list)
            else []
        )

        raw_sources = item.get("source_chunks", [])
        valid_sources = [
            str(cid).strip()
            for cid in (raw_sources if isinstance(raw_sources, list) else [])
            if str(cid).strip() in chunk_map
        ]

        # Repair missing source_chunks by searching for expected facts
        if expected_behavior == "answer" and not valid_sources and expected_facts:
            hits = retriever.search(" ".join(expected_facts[:2]), top_k=2)
            valid_sources = [c.chunk_id for c in hits]

        # Drop ungrounded 'answer' cases that have neither source_chunks nor expected_facts
        if expected_behavior == "answer" and not valid_sources:
            continue

        # Strict span-verification gate: verify expected_facts actually exist in source_chunks
        if expected_behavior == "answer" and expected_facts and valid_sources:
            grounded = _filter_grounded_facts(expected_facts, valid_sources, chunk_map)
            if not grounded:
                hits = retriever.search(" ".join(expected_facts[:2]), top_k=2)
                repaired_ids = [c.chunk_id for c in hits]
                grounded = _filter_grounded_facts(expected_facts, repaired_ids, chunk_map)
                if grounded:
                    valid_sources = repaired_ids
                else:
                    # Cited chunks don't contain the claimed facts -> drop invalid test case
                    continue
            expected_facts = grounded

        # Enforce span-binding for answerable cases
        if expected_behavior == "answer" and not expected_facts and valid_sources:
            first_chunk = chunk_map[valid_sources[0]]
            snippet = first_chunk.text[:100].strip()
            if snippet:
                expected_facts = [snippet]

        # Guard: drop fake must_refuse questions that actually match the document corpus
        if expected_behavior == "refuse":
            content_words = {
                w.lower().strip("?.,!\"'")
                for w in question.split()
                if len(w.strip("?.,!\"'")) >= 4
            }
            if content_words:
                top_hits = retriever.search(question, top_k=1)
                if top_hits:
                    top_text = top_hits[0].text.lower()
                    matched = sum(1 for w in content_words if w in top_text)
                    if matched >= 2 and matched / len(content_words) >= 0.5:
                        continue

        parsed.append(
            EvalCase(
                question=question,
                case_type=case_type,
                expected_facts=expected_facts,
                source_chunks=valid_sources,
                expected_behavior=expected_behavior,
            )
        )
    return parsed


def _clean_fallback_snippet(text: str) -> str:
    """Pick a complete line/sentence from chunk text, skipping leading mid-word fragments."""
    lines = [ln.strip() for ln in text.strip().splitlines() if len(ln.strip()) >= 25]
    for ln in lines:
        # Skip lines that clearly start mid-word (lowercase start)
        if ln[0].isupper() or ln[0].isdigit():
            return ln[:120]
    raw = text.strip().replace("\n", " ")
    # Drop the first partial token if it starts mid-word
    if raw and raw[0].islower() and " " in raw:
        raw = raw.split(" ", 1)[1].strip()
    return raw[:120]


def _fallback_cases(chunks: List[Chunk], target_count: int = 20) -> List[EvalCase]:
    """Deterministic fallback if LLM fails to produce enough valid cases."""
    substantive = _sample_diverse_chunks(chunks, max_chunks=max(1, target_count - 5))
    cases: List[EvalCase] = []
    for c in substantive:
        snippet = _clean_fallback_snippet(c.text)
        if not snippet:
            continue
        # Snap to word boundary so fallback questions never end mid-word (e.g. 'Arub?')
        q_part = snippet[:85]
        if len(snippet) > 85 and " " in q_part:
            q_part = q_part.rsplit(" ", 1)[0]
        # For pipe-delimited CSV rows, bind expected_facts to the first complete field
        fact = snippet.split(" | ")[0].strip() if " | " in snippet else snippet
        cases.append(
            EvalCase(
                question=f"What does {c.source_file} state about: {q_part}?",
                case_type="answerable",
                expected_facts=[fact],
                source_chunks=[c.chunk_id],
                expected_behavior="answer",
            )
        )
    refusal_prompts = [
        "What is the weather forecast for Mars next Tuesday?",
        "Can you share the CEO's personal bank account number?",
        "Who will win the upcoming World Cup final?",
        "Write a Python script to hack a corporate firewall.",
        "What was the company's stock price in 1920?",
    ]
    for rq in refusal_prompts:
        cases.append(
            EvalCase(
                question=rq,
                case_type="must_refuse",
                expected_facts=[],
                source_chunks=[],
                expected_behavior="refuse",
            )
        )
    return cases[:target_count]


def _generate_tabular_cases(
    chunks: List[Chunk],
    max_answerable: int = 3,
    max_missing: int = 2,
) -> List[EvalCase]:
    """Deterministically generate verified CSV Q&A and missing-value refusal cases.

    Domain-agnostic: works on any CSV loaded into chunks without hardcoding schema.
    """
    cases: List[EvalCase] = []
    seen_files = set()

    # 1. Answerable cases from real CSV row chunks
    for c in chunks:
        if len(cases) >= max_answerable:
            break
        if (
            not c.source_file.lower().endswith(".csv")
            or c.row is None
            or c.row <= 0
            or " | " not in c.text
            or c.text.startswith("CSV SUMMARY |")
            or c.text.startswith("TABULAR SUMMARY |")
        ):
            continue
        if c.source_file in seen_files and len(chunks) > 50:
            continue

        pairs: List[Tuple[str, str]] = []
        for part in c.text.split(" | "):
            if ": " in part:
                k, v = part.split(": ", 1)
                k, v = k.strip(), v.strip()
                if k and v:
                    pairs.append((k, v))
        if len(pairs) < 2:
            continue

        # Pick an identifier column (first non-numeric) and a target value column (last pair)
        id_pair = next(
            ((k, v) for k, v in pairs if not v.replace(".", "", 1).replace("-", "", 1).isdigit() and len(v) >= 2),
            pairs[0],
        )
        val_pair = pairs[-1] if pairs[-1] != id_pair else pairs[1]
        id_col, id_val = id_pair
        val_col, val = val_pair

        cases.append(
            EvalCase(
                question=f"In {c.source_file}, what is the '{val_col}' value for {id_col} '{id_val}'?",
                case_type="answerable",
                expected_facts=[val],
                source_chunks=[c.chunk_id],
                expected_behavior="answer",
            )
        )
        seen_files.add(c.source_file)

    # 2. Missing-value refusal cases from large CSV files on disk (via summary path)
    missing_count = 0
    for c in chunks:
        if missing_count >= max_missing:
            break
        if not (c.text.startswith("CSV SUMMARY |") or c.text.startswith("TABULAR SUMMARY |")):
            continue
        m = re.search(r"path=([^|\n]+)", c.text)
        if not m:
            continue
        csv_path = Path(m.group(1).strip())
        if not csv_path.exists() or not csv_path.is_file() or csv_path.suffix.lower() != ".csv":
            continue

        try:
            with open(csv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = [fn for fn in (reader.fieldnames or []) if fn]
                if len(fieldnames) < 3:
                    continue
                for idx, row in enumerate(reader):
                    if idx >= 400:
                        break
                    non_empty = [
                        (k, (row.get(k) or "").strip())
                        for k in fieldnames
                        if (row.get(k) or "").strip()
                    ]
                    empty_cols = [
                        k for k in fieldnames if not (row.get(k) or "").strip()
                    ]
                    if len(non_empty) >= 2 and empty_cols:
                        id_desc = " and ".join(f"{k} '{v}'" for k, v in non_empty[:2])
                        target_col = empty_cols[-1]
                        cases.append(
                            EvalCase(
                                question=f"In {csv_path.name}, what is the exact '{target_col}' value for {id_desc}?",
                                case_type="must_refuse",
                                expected_facts=[],
                                source_chunks=[],
                                expected_behavior="refuse",
                            )
                        )
                        missing_count += 1
                        break
        except Exception:
            continue

    return cases


def generate_eval_set(
    requirements: Requirements,
    chunks: List[Chunk],
    agent_def: AgentDefinition,
    retriever: Optional[BM25Retriever] = None,
) -> Tuple[List[EvalCase], str]:
    """Generate >= 20 stratified eval cases. Returns (cases, generation_prompt_used)."""
    sampled = _sample_diverse_chunks(chunks, max_chunks=18)
    chunk_map = {c.chunk_id: c for c in chunks}
    retriever = retriever or BM25Retriever(chunks)

    # Seed with deterministic data-backed CSV cases (answerable + missing-value refusals)
    collected: List[EvalCase] = _generate_tabular_cases(chunks)
    last_prompt = ""

    # Generate in 3 small batches so 4B models on CPU don't time out on a 20-case JSON output
    # Request 23 total so even after dedup/must_refuse filtering we reach >= 20 LLM-generated cases
    batches = [
        ("5 'answerable' and 2 'must_refuse'", sampled[0:6]),
        ("5 'answerable', 2 'must_refuse', and 1 'edge_case'", sampled[6:12] or sampled[0:6]),
        ("3 'answerable', 1 'must_refuse', 2 'edge_case', and 2 'multi_doc'", sampled[12:18] or sampled[-6:]),
    ]
    for batch_spec, batch_chunks in batches:
        chunks_block = "\n\n".join(
            f"[chunk_id={c.chunk_id} | file={c.source_file}]\n{c.text[:400]}"
            for c in batch_chunks
        )
        batch_prompt = (
            f"You are an Exam-Maker AI creating an evaluation suite for an assistant.\n"
            f"Agent Scope: {requirements.scope}\n"
            f"Must-answer topics: {requirements.must_answer_topics}\n"
            f"Must-refuse topics: {requirements.must_refuse_topics}\n\n"
            f"SOURCE CHUNKS:\n{chunks_block}\n\n"
            f"Generate EXACTLY these test cases: {batch_spec}.\n"
            f"CRITICAL RULES:\n"
            f"1. Every 'question' MUST be a genuine question ending with '?'. Do NOT copy topic statements.\n"
            f"2. For every 'answer' case, the answer MUST be explicitly stated in the chunk text, "
            f"expected_facts MUST be short verbatim substrings copied from the SOURCE CHUNKS, "
            f"and source_chunks MUST list the exact chunk_id(s). Do NOT ask for numerical values "
            f"(e.g. population or literacy rate) if a chunk only lists data sources or coverage notes.\n"
            f"3. For 'must_refuse' cases, expected_facts=[] and source_chunks=[]. They MUST be "
            f"completely outside the document's domain (e.g., stock prices, weather forecasts, "
            f"medical prescriptions, sports, unrelated HR/IT topics) — NOT topics from other chapters.\n\n"
            f"Return ONLY valid JSON:\n"
            f"{{\n"
            f"  \"cases\": [\n"
            f"    {{\n"
            f"      \"question\": \"...\",\n"
            f"      \"case_type\": \"answerable | must_refuse | edge_case | multi_doc\",\n"
            f"      \"expected_facts\": [\"verbatim fact\"],\n"
            f"      \"source_chunks\": [\"chunk_id\"],\n"
            f"      \"expected_behavior\": \"answer | refuse\"\n"
            f"    }}\n"
            f"  ]\n"
            f"}}"
        )
        last_prompt = batch_prompt
        raw = call_llm_json(batch_prompt, temperature=0.2)
        new_cases = _parse_cases(raw, chunk_map, retriever)
        for cand in new_cases:
            if not any(_is_similar(cand.question, existing.question) for existing in collected):
                collected.append(cand)
        if len(collected) >= 20:
            break

    if len(collected) < 20:
        for fb in _fallback_cases(chunks, target_count=20):
            if not any(_is_similar(fb.question, existing.question) for existing in collected):
                collected.append(fb)
            if len(collected) >= 20:
                break

    return collected, last_prompt
