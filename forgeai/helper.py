"""ForgeAI — S5 Helper Runtime.

Loads any valid declarative AgentDefinition and answers questions
using retrieved document evidence, optional bounded tool calls,
an evidence gate (one retry max), and structured citations/refusals.
"""

from typing import Dict, List, Optional, Set, Tuple

from forgeai.gateway import call_llm_json, get_default_model
from forgeai.retriever import BM25Retriever
from forgeai.schemas import (
    SCHEMA_VERSION,
    AgentDefinition,
    Chunk,
    Citation,
    HelperAnswer,
    HelperRefusal,
    HelperResponse,
)
from forgeai.tools import execute_tool


class HelperRuntime:
    """Generic runtime that executes any valid AgentDefinition."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        chunks: List[Chunk],
        model: Optional[str] = None,
        retriever: Optional[BM25Retriever] = None,
    ):
        if agent_def.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible AgentDefinition schema_version={agent_def.schema_version} "
                f"(expected {SCHEMA_VERSION})"
            )
        self.agent_def = agent_def
        self.chunks = list(chunks)
        self.chunk_map: Dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}
        self.retriever = retriever or BM25Retriever(self.chunks)
        self.model = model or agent_def.model or get_default_model()
        self.allowed_tools: Set[str] = {t.name for t in agent_def.tools}
        self.csv_paths: List[str] = self._extract_csv_paths()

    def _extract_csv_paths(self) -> List[str]:
        paths: List[str] = []
        seen: Set[str] = set()
        for c in self.chunks:
            if c.text.startswith("CSV SUMMARY | ") and "path=" in c.text:
                for part in c.text.splitlines()[0].split(" | "):
                    if part.startswith("path="):
                        p = part[5:].strip()
                        if p and p not in seen:
                            seen.add(p)
                            paths.append(p)
        return paths

    def _format_evidence(self, scored_chunks: List[Tuple[Chunk, float]]) -> str:
        lines = []
        for chunk, score in scored_chunks:
            loc = f"page={chunk.page}" if chunk.page is not None else (
                f"row={chunk.row}" if chunk.row is not None else "text"
            )
            lines.append(
                f"[chunk_id={chunk.chunk_id} | file={chunk.source_file} | {loc} | score={score:.2f}]\n"
                f"{chunk.text}"
            )
        return "\n\n".join(lines)

    def _rewrite_query(self, question: str) -> str:
        prompt = (
            f"Rewrite this search query into 3-6 concise keywords to better match "
            f"source documents. Return JSON: {{\"query\": \"...\"}}\n\n"
            f"Question: {question}"
        )
        res = call_llm_json(prompt, model=self.model, temperature=0.0)
        rewritten = res.get("query")
        if isinstance(rewritten, str) and rewritten.strip():
            return rewritten.strip()
        return question

    def _retrieve_with_gate(self, question: str) -> List[Tuple[Chunk, float]]:
        top_k = max(1, self.agent_def.top_k)
        results = self.retriever.search_with_scores(question, top_k=top_k)
        best_score = results[0][1] if results else 0.0

        # Evidence gate: one retry with rewritten query if initial evidence is weak
        if not results or best_score < self.agent_def.similarity_threshold:
            rewritten = self._rewrite_query(question)
            if rewritten != question:
                retry_results = self.retriever.search_with_scores(rewritten, top_k=top_k)
                if retry_results and (
                    not results or retry_results[0][1] > best_score
                ):
                    return retry_results
        return results

    def _build_prompt(
        self,
        question: str,
        evidence_text: str,
        tool_output: str = "",
    ) -> str:
        tools_desc = ", ".join(sorted(self.allowed_tools)) if self.allowed_tools else "none"
        csv_hint = (
            f"Available CSV files: {', '.join(self.csv_paths)}\n"
            if self.csv_paths and "csv_lookup" in self.allowed_tools
            else ""
        )
        tool_section = f"\nTool Output:\n{tool_output}\n" if tool_output else ""

        return (
            f"You are answering a user question strictly using the provided document evidence.\n"
            f"Allowed tools: {tools_desc}\n"
            f"{csv_hint}\n"
            f"EVIDENCE:\n{evidence_text}\n"
            f"{tool_section}\n"
            f"USER QUESTION: {question}\n\n"
            f"RULES:\n"
            f"1. Answer ONLY from the EVIDENCE above (and Tool Output if provided). Do NOT use outside knowledge.\n"
            f"2. NUMERICAL RULE: NEVER state a percentage, count, year, or statistic unless that exact number "
            f"appears verbatim in EVIDENCE or Tool Output above. If the exact statistic is missing, refuse or state only what is explicitly recorded.\n"
            f"3. If EVIDENCE or Tool Output contains relevant facts for the question, answer using ONLY those facts — do NOT falsely refuse.\n"
            f"4. Refuse ONLY if the evidence is genuinely missing, off-topic, or out of scope.\n"
            f"5. Every factual claim must cite a chunk_id from the EVIDENCE and a verbatim span.\n"
            f"6. Return ONLY valid JSON matching one of these two shapes:\n"
            f"Shape A (when evidence supports an answer):\n"
            f"{{\n"
            f"  \"response_type\": \"answer\",\n"
            f"  \"answer\": \"your concise grounded answer\",\n"
            f"  \"claims\": [\"claim 1\", \"claim 2\"],\n"
            f"  \"citations\": [{{\"chunk_id\": \"...\", \"span\": \"verbatim quote from chunk\"}}],\n"
            f"  \"tool_call\": null,\n"
            f"  \"confidence\": 0.85\n"
            f"}}\n"
            f"Optional: if you need a single allowed tool call first, set \"tool_call\": {{\"name\": \"tool_name\", \"args\": {{...}}}}.\n"
            f"Shape B (when evidence is missing, ambiguous, or out of scope):\n"
            f"{{\n"
            f"  \"response_type\": \"refusal\",\n"
            f"  \"reason\": \"no_evidence | ambiguous | out_of_scope\",\n"
            f"  \"explanation\": \"clear explanation of what is missing or out of scope\"\n"
            f"}}\n"
        )

    def _parse_response(self, raw: dict, tools_used: List[str]) -> HelperResponse:
        if "error" in raw and "response_type" not in raw:
            return HelperResponse(
                response_type="refusal",
                refusal=HelperRefusal(
                    reason="no_evidence",
                    explanation=f"Model call failed: {raw.get('error')}",
                ),
            )

        resp_type = str(raw.get("response_type", "")).lower().strip()
        if resp_type == "refusal" or (not raw.get("answer") and raw.get("explanation")):
            reason = str(raw.get("reason", "no_evidence")).strip()
            if reason not in {"no_evidence", "ambiguous", "out_of_scope"}:
                reason = "no_evidence"
            return HelperResponse(
                response_type="refusal",
                refusal=HelperRefusal(
                    reason=reason,
                    explanation=str(
                        raw.get("explanation", "Insufficient evidence in documents.")
                    ),
                ),
            )

        answer_text = str(raw.get("answer", "")).strip()
        if not answer_text:
            return HelperResponse(
                response_type="refusal",
                refusal=HelperRefusal(
                    reason="no_evidence",
                    explanation="No grounded answer could be produced from the documents.",
                ),
            )

        claims = [str(c) for c in raw.get("claims", []) if str(c).strip()]
        raw_citations = raw.get("citations", [])
        citations: List[Citation] = []
        valid_citations = 0
        if isinstance(raw_citations, list):
            for item in raw_citations:
                if isinstance(item, dict):
                    cid = str(item.get("chunk_id", "")).strip()
                    span = str(item.get("span", "")).strip()
                    if cid:
                        citations.append(Citation(chunk_id=cid, span=span))
                        if cid in self.chunk_map:
                            valid_citations += 1

        try:
            confidence = float(raw.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        if citations and valid_citations < len(citations):
            confidence = min(confidence, 0.4)
        elif not citations:
            confidence = min(confidence, 0.3)

        return HelperResponse(
            response_type="answer",
            grounded_answer=HelperAnswer(
                answer=answer_text,
                claims=claims or [answer_text],
                citations=citations,
                tools_used=tools_used,
                confidence=confidence,
            ),
        )

    def answer(self, question: str) -> HelperResponse:
        """Answer a question using retrieved evidence. Returns grounded answer or refusal."""
        if not question or not question.strip():
            return HelperResponse(
                response_type="refusal",
                refusal=HelperRefusal(
                    reason="ambiguous",
                    explanation="Empty question provided.",
                ),
            )

        try:
            scored = self._retrieve_with_gate(question)
            if not scored:
                return HelperResponse(
                    response_type="refusal",
                    refusal=HelperRefusal(
                        reason="no_evidence",
                        explanation="No relevant passages found in the loaded documents.",
                    ),
                )

            evidence_text = self._format_evidence(scored)
            prompt = self._build_prompt(question, evidence_text)
            raw = call_llm_json(
                prompt=prompt,
                system=self.agent_def.system_prompt,
                model=self.model,
                temperature=0.0,
            )
            if "error" in raw and raw.get("raw"):
                repair_prompt = (
                    "Convert the following draft into valid JSON matching Shape A "
                    "(response_type='answer', answer, claims, citations, tool_call, confidence) "
                    "or Shape B (response_type='refusal', reason, explanation). "
                    f"Return JSON ONLY:\n\n{str(raw['raw'])[:2000]}"
                )
                repaired = call_llm_json(prompt=repair_prompt, model=self.model, temperature=0.0, max_retries=1)
                if "error" not in repaired:
                    raw = repaired

            tools_used: List[str] = []
            tool_call = raw.get("tool_call")
            if isinstance(tool_call, dict) and tool_call.get("name"):
                t_name = str(tool_call["name"]).strip()
                if t_name in self.allowed_tools:
                    t_args = tool_call.get("args") or {}
                    if not isinstance(t_args, dict):
                        t_args = {}
                    tool_res = execute_tool(t_name, **t_args)
                    tools_used.append(t_name)
                    prompt2 = self._build_prompt(
                        question, evidence_text, tool_output=f"{t_name} -> {tool_res}"
                    )
                    raw = call_llm_json(
                        prompt=prompt2,
                        system=self.agent_def.system_prompt,
                        model=self.model,
                        temperature=0.0,
                    )

            return self._parse_response(raw, tools_used)
        except Exception as exc:
            return HelperResponse(
                response_type="refusal",
                refusal=HelperRefusal(
                    reason="no_evidence",
                    explanation=f"Runtime error while answering: {exc}",
                ),
            )
