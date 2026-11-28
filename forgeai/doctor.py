"""ForgeAI — S7 Doctor (Critic-Optimizer).

Diagnoses failures from a Scorecard and applies ONE targeted patch per round
(retrieval param, prompt edit, threshold tweak, or refusal relaxation).
Enforces early stopping and the same-disease-twice escalation rule.
"""

from typing import List, Optional, Tuple

from forgeai.gateway import call_llm_json
from forgeai.schemas import (
    AgentDefinition,
    Chunk,
    EvalCase,
    PatchRecord,
    Scorecard,
)


def optimize(
    agent_def: AgentDefinition,
    scorecard: Scorecard,
    chunks: List[Chunk],
    eval_cases: List[EvalCase],
    round_num: int,
    prev_dominant_category: Optional[str] = None,
) -> Tuple[AgentDefinition, PatchRecord]:
    """Analyze failures, apply ONE targeted fix. Returns (new_agent_def, patch_record)."""
    failed_cases = [c for c in scorecard.per_case if not c.passed]

    if len(failed_cases) <= 1:
        return agent_def, PatchRecord(
            round_num=round_num,
            target_cases=[c.case_id for c in failed_cases],
            diagnosis="Only 0-1 failures remaining; stopping early.",
            failure_category="none",
            patch_type="none",
            patch_description="No patch applied (early stop threshold reached).",
            score_before=scorecard.score,
            score_after=scorecard.score,
            accepted=False,
        )

    # Find dominant failure category
    by_cat = scorecard.by_category or {}
    if by_cat:
        dominant = max(by_cat.items(), key=lambda kv: kv[1])[0]
    else:
        dominant = failed_cases[0].failure_category or "prompt_defect"

    target_cases = [
        c.case_id for c in failed_cases if c.failure_category == dominant
    ] or [c.case_id for c in failed_cases[:3]]

    # Same-disease-twice escalation rule
    if prev_dominant_category and dominant == prev_dominant_category:
        return agent_def, PatchRecord(
            round_num=round_num,
            target_cases=target_cases,
            diagnosis=f"Same failure category '{dominant}' dominated two rounds in a row.",
            failure_category=dominant,
            patch_type="escalated",
            patch_description="Unfixable within formulary; escalating instead of over-patching.",
            score_before=scorecard.score,
            score_after=scorecard.score,
            accepted=False,
        )

    patched = agent_def.model_copy(deep=True)
    patched.version = agent_def.version + 1
    patch_type = "prompt_edit"
    patch_desc = ""
    diagnosis = f"Dominant failure category: {dominant} ({by_cat.get(dominant, len(target_cases))} cases)."

    # Cap total appended text to prevent prompt bloat across rounds
    MAX_APPENDED_CHARS = 1500
    _original_prompt_len = len(patched.system_prompt)

    if dominant == "retrieval_miss":
        patch_type = "retrieval_param"
        old_k = patched.top_k
        patched.top_k = min(12, old_k + 2)
        if patched.similarity_threshold > 0.1:
            patched.similarity_threshold = round(max(0.05, patched.similarity_threshold - 0.1), 2)
        patch_desc = (
            f"Increased top_k from {old_k} to {patched.top_k} and lowered "
            f"similarity_threshold to {patched.similarity_threshold}."
        )

    elif dominant == "hallucination":
        patch_type = "prompt_edit"
        guard_rule = (
            "\n\nSTRICT GROUNDING RULE: You MUST only state facts explicitly present in the "
            "retrieved evidence chunks and cite their exact chunk_id. Never extrapolate or "
            "guess. If the evidence is incomplete or off-topic, return a structured refusal."
        )
        if "STRICT GROUNDING RULE" not in patched.system_prompt:
            patched.system_prompt = patched.system_prompt.strip() + guard_rule
        old_thresh = patched.similarity_threshold
        patched.similarity_threshold = round(min(1.0, old_thresh + 0.1), 2)
        patch_desc = (
            f"Added strict grounding rule to system_prompt and raised "
            f"similarity_threshold from {old_thresh} to {patched.similarity_threshold}."
        )

    elif dominant == "wrong_refusal":
        patch_type = "threshold_tweak"
        missed_questions = [
            c.question for c in failed_cases if c.failure_category == "wrong_refusal"
        ][:3]
        old_thresh = patched.similarity_threshold
        old_k = patched.top_k
        patched.similarity_threshold = round(max(0.0, old_thresh - 0.15), 2)
        patched.top_k = min(12, old_k + 2)
        relax_rule = (
            f"\n\nANSWERING GUIDANCE: Do NOT refuse questions when relevant evidence exists "
            f"in the retrieved chunks (even if partial). Addressable examples include: "
            f"{'; '.join(missed_questions)}."
        )
        patched.system_prompt = patched.system_prompt.strip() + relax_rule
        patch_desc = (
            f"Lowered similarity_threshold from {old_thresh} to {patched.similarity_threshold}, "
            f"increased top_k from {old_k} to {patched.top_k}, and added guidance against over-refusal."
        )

    else:  # prompt_defect
        patch_type = "prompt_edit"
        sample_failures = "\n".join(
            f"- Q: {c.question} | Details: {c.details}"
            for c in failed_cases[:4]
        )
        prompt = (
            f"You are an AI Debugging Specialist. The agent failed these test cases due to prompt_defect:\n"
            f"{sample_failures}\n\n"
            f"Write ONE concise instruction rule (2-3 sentences max) to append to the agent's "
            f"system prompt to fix these failures without breaking other behavior.\n"
            f"Return ONLY valid JSON: {{\"rule\": \"...\", \"diagnosis\": \"...\"}}"
        )
        res = call_llm_json(prompt, temperature=0.0)
        rule = str(res.get("rule") or "").strip()
        if not rule:
            rule = (
                "Always include all specific numbers, dates, conditions, and source chunk_ids "
                "from the retrieved evidence directly in your answer."
            )
        if res.get("diagnosis"):
            diagnosis = str(res["diagnosis"]).strip()
        patched.system_prompt = patched.system_prompt.strip() + f"\n\nTARGETED FIX: {rule}"
        patch_desc = f"Appended targeted instruction to system_prompt: {rule[:160]}"

    # Enforce prompt growth cap: truncate appended content if it exceeds budget
    appended_len = len(patched.system_prompt) - _original_prompt_len
    if appended_len > MAX_APPENDED_CHARS:
        patched.system_prompt = (
            patched.system_prompt[:_original_prompt_len + MAX_APPENDED_CHARS]
        )
        patch_desc += f" (truncated to {MAX_APPENDED_CHARS} chars to prevent prompt bloat)"

    record = PatchRecord(
        round_num=round_num,
        target_cases=target_cases,
        diagnosis=diagnosis,
        failure_category=dominant,
        patch_type=patch_type,
        patch_description=patch_desc,
        score_before=scorecard.score,
        score_after=scorecard.score,  # updated by pipeline after re-evaluation
        accepted=True,
    )
    return patched, record
