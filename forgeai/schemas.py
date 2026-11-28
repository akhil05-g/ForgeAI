"""ForgeAI — Pydantic schemas for all pipeline artifacts.

Every module in the pipeline produces and consumes these models.
They are the single source of truth for data shapes.
Schema-versioned so the runtime can reject stale blueprints.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
import uuid


SCHEMA_VERSION = 1


# ── S0: Loader ──────────────────────────────────────────────

class FileVerdict(BaseModel):
    """Per-file loading result."""
    filename: str
    status: str = Field(
        description="loaded | skipped:corrupt | skipped:no_text_layer "
                    "| skipped:unsupported_format | skipped:empty"
    )
    pages: Optional[int] = None
    rows: Optional[int] = None
    chunks: int = 0
    error: Optional[str] = None


class Chunk(BaseModel):
    """A single document chunk with provenance."""
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    source_file: str
    doc_hash: str
    page: Optional[int] = None
    row: Optional[int] = None
    text: str
    char_start: int = 0
    char_end: int = 0


class LoadReport(BaseModel):
    """Summary of document loading."""
    files: List[FileVerdict] = []
    total_chunks: int = 0
    total_files: int = 0
    loaded_files: int = 0
    skipped_files: int = 0


# ── S1: Interviewer ─────────────────────────────────────────

class Requirements(BaseModel):
    """Structured requirements from the intake interview."""
    scope: str = ""
    audience: str = ""
    tone: str = "professional"
    must_answer_topics: List[str] = []
    must_refuse_topics: List[str] = []
    tools_needed: List[str] = []
    additional_notes: str = ""
    inferred_fields: Dict[str, str] = Field(
        default_factory=dict,
        description="field_name -> rationale (auto-mode only)"
    )


# ── S2: Scout ───────────────────────────────────────────────

class TopicGroundability(BaseModel):
    """Groundability verdict for one topic."""
    topic: str
    status: str = Field(
        description="supported | partially_supported | unsupported"
    )
    evidence_count: int = 0
    sample_evidence: List[str] = Field(
        default_factory=list,
        description="Short text snippets from matching chunks"
    )
    rationale: str = ""


class GroundabilityReport(BaseModel):
    """Scout's full groundability report."""
    topics: List[TopicGroundability] = []
    hard_flag: bool = False
    flag_reason: str = ""
    summary: str = ""


# ── S3: Builder ─────────────────────────────────────────────

class ToolConfig(BaseModel):
    """A tool attached to the agent, with justification."""
    name: str
    justification: str


class AgentDefinition(BaseModel):
    """Complete declarative agent blueprint.
    The Helper runtime loads this — no code edits needed."""
    schema_version: int = SCHEMA_VERSION
    name: str = ""
    system_prompt: str = ""
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    similarity_threshold: float = 0.3
    tools: List[ToolConfig] = []
    refusal_policy: str = "refuse_when_no_evidence"
    version: int = 1
    model: str = "qwen3:4b"


# ── S4: Exam Maker ──────────────────────────────────────────

class EvalCase(BaseModel):
    """One test case in the auto-generated eval set."""
    case_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    question: str
    case_type: str = Field(
        description="answerable | must_refuse | edge_case | multi_doc"
    )
    expected_facts: List[str] = Field(
        default_factory=list,
        description="Key facts the answer must contain (verbatim from docs)"
    )
    source_chunks: List[str] = Field(
        default_factory=list,
        description="chunk_ids where the answer can be found"
    )
    expected_behavior: str = Field(
        description="answer | refuse"
    )


# ── S5: Helper ──────────────────────────────────────────────

class Citation(BaseModel):
    """A citation linking a claim to a document chunk."""
    chunk_id: str
    span: str


class HelperAnswer(BaseModel):
    """A grounded answer from the Helper."""
    answer: str
    claims: List[str] = []
    citations: List[Citation] = []
    tools_used: List[str] = []
    confidence: float = 0.0


class HelperRefusal(BaseModel):
    """A structured refusal from the Helper."""
    reason: str = Field(
        description="no_evidence | ambiguous | out_of_scope"
    )
    explanation: str = ""


class HelperResponse(BaseModel):
    """Discriminated union: grounded answer OR structured refusal."""
    response_type: str = Field(description="answer | refusal")
    grounded_answer: Optional[HelperAnswer] = None
    refusal: Optional[HelperRefusal] = None


# ── S6: Teacher ─────────────────────────────────────────────

class CaseScore(BaseModel):
    """Score for one eval case."""
    case_id: str
    question: str = ""
    passed: bool = False
    checks: Dict[str, bool] = Field(default_factory=dict)
    failure_category: Optional[str] = Field(
        default=None,
        description="retrieval_miss | prompt_defect | hallucination | wrong_refusal"
    )
    details: str = ""
    helper_response: Optional[HelperResponse] = None


class Scorecard(BaseModel):
    """Scorecard for one evaluation round."""
    round_num: int
    total: int = 0
    passed: int = 0
    failed: int = 0
    score: float = 0.0
    per_case: List[CaseScore] = []
    by_category: Dict[str, int] = Field(default_factory=dict)


# ── S7: Doctor ──────────────────────────────────────────────

class PatchRecord(BaseModel):
    """Record of one Doctor patch."""
    round_num: int
    target_cases: List[str] = []
    diagnosis: str = ""
    failure_category: str = ""
    patch_type: str = Field(
        default="",
        description="retrieval_param | prompt_edit | threshold_tweak | tool_edit"
    )
    patch_description: str = ""
    score_before: float = 0.0
    score_after: float = 0.0
    regressed_cases: List[str] = []
    accepted: bool = True


# ── S8: Scribe / Final Report ───────────────────────────────

class RunReport(BaseModel):
    """Complete run report — the factory's honest, verifiable output."""
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat()
    )
    brief: str = ""
    mode: str = "auto"
    load_report: Optional[LoadReport] = None
    requirements: Optional[Requirements] = None
    groundability: Optional[GroundabilityReport] = None
    agent_definition: Optional[AgentDefinition] = None
    scorecards: List[Scorecard] = []
    patches: List[PatchRecord] = []
    final_score: float = 0.0
    holdout_score: Optional[float] = None
    holdout_passed: int = 0
    holdout_total: int = 0
    unresolved_failures: List[Dict[str, Any]] = []
    refused_and_why: List[str] = []
    summary: str = ""
    exit_code: int = 0
    exit_reason: str = ""
