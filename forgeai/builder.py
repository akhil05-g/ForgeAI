"""ForgeAI — S3 Builder.

Produces a declarative, schema-versioned AgentDefinition from
requirements, groundability report, and document samples.
Enforces strict tool justification against the registry.
"""

from typing import List

from forgeai.gateway import call_llm_json, get_default_model
from forgeai.schemas import (
    SCHEMA_VERSION,
    AgentDefinition,
    Chunk,
    GroundabilityReport,
    Requirements,
    ToolConfig,
)
from forgeai.tools import get_available_tool_names, get_tool_descriptions


def build_agent(
    requirements: Requirements,
    groundability: GroundabilityReport,
    chunks: List[Chunk],
) -> AgentDefinition:
    """Generate a complete declarative agent definition."""
    available_names = set(get_available_tool_names())
    tools_desc = "\n".join(
        f"- {t['name']}: {t['description']}" for t in get_tool_descriptions()
    )

    unsupported_topics = [
        t.topic for t in groundability.topics if t.status == "unsupported"
    ]
    supported_topics = [
        t.topic
        for t in groundability.topics
        if t.status in {"supported", "partially_supported"}
    ]
    all_refuse = list(dict.fromkeys(requirements.must_refuse_topics + unsupported_topics))

    sample_docs = "\n".join(
        f"[{c.source_file}] {c.text[:250].replace(chr(10), ' ')}"
        for c in chunks[:5]
    )

    prompt = (
        f"You are an AI Agent Architect. Design a declarative agent blueprint.\n\n"
        f"REQUIREMENTS:\n"
        f"- Scope: {requirements.scope}\n"
        f"- Audience: {requirements.audience}\n"
        f"- Tone: {requirements.tone}\n"
        f"- Supported must-answer topics: {supported_topics or requirements.must_answer_topics}\n"
        f"- Must-refuse topics (including unsupported): {all_refuse}\n"
        f"- Suggested tools from intake: {requirements.tools_needed}\n\n"
        f"DOCUMENT SAMPLES:\n{sample_docs}\n\n"
        f"AVAILABLE TOOLS:\n{tools_desc}\n\n"
        f"RULES:\n"
        f"1. Write a clear system_prompt defining role, audience, tone, must-answer topics, "
        f"explicit must-refuse topics, strict rule to answer ONLY from evidence and cite sources, "
        f"and rule to refuse when evidence is insufficient.\n"
        f"2. Attach ONLY tools strictly justified by the brief and documents. "
        f"For example, an HR policy bot does NOT get 'weather'. Every attached tool MUST have a justification.\n"
        f"3. Choose sensible retrieval params: chunk_size (300-800), chunk_overlap (30-100), top_k (3-8).\n\n"
        f"Return ONLY valid JSON:\n"
        f"{{\n"
        f"  \"name\": \"short-agent-name\",\n"
        f"  \"system_prompt\": \"...\",\n"
        f"  \"chunk_size\": 500,\n"
        f"  \"chunk_overlap\": 50,\n"
        f"  \"top_k\": 5,\n"
        f"  \"similarity_threshold\": 0.3,\n"
        f"  \"tools\": [{{\"name\": \"tool_name\", \"justification\": \"why needed\"}}],\n"
        f"  \"refusal_policy\": \"refuse_when_no_evidence\"\n"
        f"}}"
    )

    raw = call_llm_json(prompt, temperature=0.0)
    default_model = get_default_model()

    if "error" in raw and "system_prompt" not in raw:
        refuse_str = ", ".join(all_refuse) if all_refuse else "any topic outside the documents"
        fallback_prompt = (
            f"You are a {requirements.tone} assistant for {requirements.audience}. "
            f"Scope: {requirements.scope}. "
            f"Answer ONLY using the provided document evidence and cite chunk IDs. "
            f"You MUST refuse questions about: {refuse_str}, or anything lacking evidence."
        )
        return AgentDefinition(
            schema_version=SCHEMA_VERSION,
            name="forgeai-agent",
            system_prompt=fallback_prompt,
            chunk_size=500,
            chunk_overlap=50,
            top_k=5,
            similarity_threshold=0.3,
            tools=[],
            refusal_policy="refuse_when_no_evidence",
            version=1,
            model=default_model,
        )

    has_csv = any(c.source_file.lower().endswith(".csv") for c in chunks)

    valid_tools: List[ToolConfig] = []
    raw_tools = raw.get("tools", [])
    if isinstance(raw_tools, list):
        for t in raw_tools:
            if isinstance(t, dict):
                t_name = str(t.get("name", "")).strip()
                t_just = str(t.get("justification", "")).strip()
                if t_name == "csv_lookup" and not has_csv:
                    continue
                if t_name in available_names and t_just:
                    valid_tools.append(ToolConfig(name=t_name, justification=t_just))

    def _clamp_int(val, lo: int, hi: int, default: int) -> int:
        try:
            return max(lo, min(hi, int(val)))
        except (TypeError, ValueError):
            return default

    def _clamp_float(val, lo: float, hi: float, default: float) -> float:
        try:
            return max(lo, min(hi, float(val)))
        except (TypeError, ValueError):
            return default

    return AgentDefinition(
        schema_version=SCHEMA_VERSION,
        name=str(raw.get("name") or "forgeai-agent").strip(),
        system_prompt=str(raw.get("system_prompt") or "").strip()
        or f"You are a {requirements.tone} assistant. Scope: {requirements.scope}. Only answer from evidence.",
        chunk_size=_clamp_int(raw.get("chunk_size"), 200, 1500, 500),
        chunk_overlap=_clamp_int(raw.get("chunk_overlap"), 0, 300, 50),
        top_k=_clamp_int(raw.get("top_k"), 2, 12, 5),
        similarity_threshold=_clamp_float(raw.get("similarity_threshold"), 0.0, 2.0, 0.3),
        tools=valid_tools,
        refusal_policy=str(raw.get("refusal_policy") or "refuse_when_no_evidence").strip(),
        version=1,
        model=default_model,
    )
