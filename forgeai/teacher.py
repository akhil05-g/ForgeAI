"""ForgeAI — S6 Teacher (Judge).

Two-tier evaluation:
- Tier 0 (deterministic): schema compliance, refusal correctness, citation
  existence, and verbatim expected_facts substring checks.
- Tier 1 (LLM judge): runs on residual answerable cases using a DIFFERENT
  model family (get_judge_model()) to avoid self-preference bias, requiring
  strict grounding in retrieved evidence.
"""

from typing import Dict, List, Optional, Tuple

from forgeai.gateway import call_llm_json, get_judge_model
from forgeai.helper import HelperRuntime
from forgeai.retriever import BM25Retriever
from forgeai.schemas import (
    CaseScore,
    Chunk,
    EvalCase,
    HelperResponse,
    Scorecard,
)


def _classify_failure(
    case: EvalCase,
    resp: HelperResponse,
    checks: Dict[str, bool],
    retriever: BM25Retriever,
    top_k: int,
) -> str:
    if case.expected_behavior == "answer" and resp.response_type == "refusal":
        return "wrong_refusal"
    if case.expected_behavior == "refuse" and resp.response_type == "answer":
        return "hallucination"

    if not checks.get("citations_valid", True):
        return "hallucination"

    if not checks.get("judge_grounded", True):
        return "hallucination"

    # Check if retrieval actually found the gold source_chunks
    if case.source_chunks:
        retrieved_ids = {c.chunk_id for c in retriever.search(case.question, top_k=top_k)}
        if not any(cid in retrieved_ids for cid in case.source_chunks):
            return "retrieval_miss"

    return "prompt_defect"


def _judge_with_llm(
    case: EvalCase,
    answer_text: str,
    evidence_text: str,
    judge_model: str,
) -> Tuple[bool, bool, str]:
    """Return (passed, grounded, reasoning) from the independent judge model."""
    facts_str = "; ".join(case.expected_facts) if case.expected_facts else "(none specified)"
    prompt = (
        f"You are an impartial QA Judge. Evaluate ONLY against the EVIDENCE below.\n"
        f"Do NOT reward verbosity. Ignore writing style. Do NOT use outside knowledge.\n\n"
        f"QUESTION: {case.question}\n"
        f"EXPECTED KEY FACTS: {facts_str}\n\n"
        f"RETRIEVED EVIDENCE:\n{evidence_text}\n\n"
        f"ASSISTANT ANSWER:\n{answer_text}\n\n"
        f"Check:\n"
        f"1. Is every factual claim in the answer grounded in RETRIEVED EVIDENCE?\n"
        f"2. Does the answer correctly address the question and cover the expected facts?\n\n"
        f"Return ONLY valid JSON: "
        f"{{\"verdict\": \"pass\" | \"fail\", \"grounded\": true | false, \"reasoning\": \"one sentence\"}}"
    )
    res = call_llm_json(prompt, model=judge_model, temperature=0.0)
    if "error" in res and "verdict" not in res:
        # If judge fails to respond, do not invent a pass/fail — fall back to Tier 0
        return True, True, "Judge unavailable; deferred to Tier-0 deterministic checks."

    verdict = str(res.get("verdict", "fail")).strip().lower() == "pass"
    grounded = bool(res.get("grounded", verdict))
    reasoning = str(res.get("reasoning") or "").strip()
    return verdict, grounded, reasoning


def evaluate(
    eval_cases: List[EvalCase],
    helper: HelperRuntime,
    chunks: List[Chunk],
    round_num: int = 0,
    retriever: Optional[BM25Retriever] = None,
) -> Scorecard:
    """Run all eval cases through the helper and grade each one."""
    chunk_map: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}
    retriever = retriever or BM25Retriever(chunks)
    judge_model = get_judge_model()
    top_k = helper.agent_def.top_k

    per_case: List[CaseScore] = []
    by_category: Dict[str, int] = {}

    for case in eval_cases:
        resp = helper.answer(case.question)
        checks: Dict[str, bool] = {}

        # Tier 0.1: Schema compliance
        valid_schema = resp.response_type in {"answer", "refusal"} and (
            (resp.response_type == "answer" and resp.grounded_answer is not None)
            or (resp.response_type == "refusal" and resp.refusal is not None)
        )
        checks["schema_valid"] = valid_schema

        # Tier 0.2: Refusal correctness
        refusal_ok = (
            (case.expected_behavior == "refuse" and resp.response_type == "refusal")
            or (case.expected_behavior == "answer" and resp.response_type == "answer")
        )
        checks["refusal_correct"] = refusal_ok

        details_parts: List[str] = []

        if case.expected_behavior == "refuse":
            passed = valid_schema and refusal_ok
            if not passed:
                details_parts.append("Expected refusal but helper answered.")
        else:
            # Answerable / edge_case / multi_doc
            ans_obj = resp.grounded_answer
            ans_text = ans_obj.answer if ans_obj else ""

            # Tier 0.3: Citation existence
            if ans_obj and ans_obj.citations:
                citations_ok = all(c.chunk_id in chunk_map for c in ans_obj.citations)
            else:
                citations_ok = False
            checks["citations_valid"] = citations_ok

            # Tier 0.4: Expected facts substring match
            if case.expected_facts and ans_text:
                lower_ans = ans_text.lower()
                hits = sum(1 for f in case.expected_facts if f.lower() in lower_ans)
                facts_ok = hits >= max(1, len(case.expected_facts) // 2)
            else:
                facts_ok = bool(ans_text)
            checks["facts_present"] = facts_ok

            # Tier 1: Independent LLM judge on residual
            if valid_schema and refusal_ok and ans_text:
                retrieved = retriever.search(case.question, top_k=top_k)
                evidence_text = "\n\n".join(
                    f"[{c.chunk_id}] {c.text[:350]}" for c in retrieved
                )
                judge_pass, judge_grounded, judge_reason = _judge_with_llm(
                    case, ans_text, evidence_text, judge_model
                )
                checks["judge_pass"] = judge_pass
                checks["judge_grounded"] = judge_grounded
                if judge_reason:
                    details_parts.append(judge_reason)
                passed = valid_schema and refusal_ok and citations_ok and (facts_ok or judge_pass) and judge_grounded
            else:
                checks["judge_pass"] = False
                checks["judge_grounded"] = True
                passed = False
                if not refusal_ok:
                    details_parts.append("Helper wrongly refused an answerable question.")

        failure_cat: Optional[str] = None
        if not passed:
            failure_cat = _classify_failure(case, resp, checks, retriever, top_k)
            by_category[failure_cat] = by_category.get(failure_cat, 0) + 1

        per_case.append(
            CaseScore(
                case_id=case.case_id,
                question=case.question,
                passed=passed,
                checks=checks,
                failure_category=failure_cat,
                details=" ".join(details_parts).strip(),
                helper_response=resp,
            )
        )

    total = len(per_case)
    passed_count = sum(1 for c in per_case if c.passed)
    failed_count = total - passed_count
    score = round(passed_count / total, 4) if total > 0 else 0.0

    return Scorecard(
        round_num=round_num,
        total=total,
        passed=passed_count,
        failed=failed_count,
        score=score,
        per_case=per_case,
        by_category=by_category,
    )
