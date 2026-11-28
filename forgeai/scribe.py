"""ForgeAI — S8 Scribe (Honest Reporter).

Renders report.md and report.json exclusively from RunReport ledger data.
All numbers are computed in Python; the LLM only writes a short prose
summary (never trusted to emit metrics). Verifies scorecard integrity.
"""

from pathlib import Path
from typing import List

from forgeai.gateway import call_llm
from forgeai.schemas import RunReport


def _verify_integrity(run_report: RunReport) -> List[str]:
    issues: List[str] = []
    for sc in run_report.scorecards:
        if sc.total != len(sc.per_case):
            issues.append(
                f"Round {sc.round_num}: total={sc.total} != len(per_case)={len(sc.per_case)}"
            )
        actual_passed = sum(1 for c in sc.per_case if c.passed)
        if sc.passed != actual_passed:
            issues.append(
                f"Round {sc.round_num}: passed={sc.passed} != actual_passed={actual_passed}"
            )
    return issues


def generate_report(run_report: RunReport, run_dir: str) -> str:
    """Render report.md from RunReport data and write report.md + report.json."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    integrity_issues = _verify_integrity(run_report)
    lines: List[str] = []

    if integrity_issues:
        lines.append("> **INTEGRITY WARNING:** Ledger verification detected mismatches:")
        for issue in integrity_issues:
            lines.append(f"> - {issue}")
        lines.append("")

    lines.append(f"# ForgeAI Run Report — `{run_report.run_id}`")
    lines.append("")
    lines.append(f"- **Timestamp:** {run_report.timestamp}")
    lines.append(f"- **Mode:** {run_report.mode}")
    lines.append(f"- **Exit Code:** {run_report.exit_code} ({run_report.exit_reason or 'OK'})")
    lines.append(f"- **Final Score (Dev/Tuning):** {run_report.final_score * 100:.1f}%")
    if run_report.holdout_score is not None:
        lines.append(
            f"- **Holdout Score (Frozen Unseen Split):** {run_report.holdout_score * 100:.1f}% "
            f"({run_report.holdout_passed}/{run_report.holdout_total})"
        )
    lines.append("")
    lines.append("## Brief")
    lines.append(f"> {run_report.brief}")
    lines.append("")

    # Document Loading
    lines.append("## 1. Document Loading (S0)")
    if run_report.load_report:
        lr = run_report.load_report
        lines.append(
            f"Loaded **{lr.loaded_files}/{lr.total_files}** files "
            f"(**{lr.total_chunks}** total chunks, **{lr.skipped_files}** skipped)."
        )
        lines.append("")
        lines.append("| File | Status | Chunks | Notes |")
        lines.append("|---|---|---|---|")
        for fv in lr.files:
            lines.append(
                f"| `{fv.filename}` | `{fv.status}` | {fv.chunks} | {fv.error or '-'} |"
            )
    else:
        lines.append("_No document load report recorded._")
    lines.append("")

    # Requirements
    lines.append("## 2. Requirements (S1)")
    if run_report.requirements:
        req = run_report.requirements
        lines.append(f"- **Scope:** {req.scope}")
        lines.append(f"- **Audience:** {req.audience}")
        lines.append(f"- **Tone:** {req.tone}")
        lines.append(f"- **Must-Answer:** {', '.join(req.must_answer_topics) or 'none'}")
        lines.append(f"- **Must-Refuse:** {', '.join(req.must_refuse_topics) or 'none'}")
        if req.inferred_fields:
            lines.append("- **Inferred Fields (auto-mode):**")
            for k, v in req.inferred_fields.items():
                lines.append(f"  - `{k}`: {v}")
    else:
        lines.append("_Requirements stage did not complete._")
    lines.append("")

    # Groundability
    lines.append("## 3. Groundability Assessment (S2)")
    if run_report.groundability:
        gr = run_report.groundability
        lines.append(f"**Summary:** {gr.summary}")
        if gr.hard_flag:
            lines.append(f"\n> **HARD FLAG:** {gr.flag_reason}")
        lines.append("")
        lines.append("| Topic | Status | Evidence Chunks | Rationale |")
        lines.append("|---|---|---|---|")
        for t in gr.topics:
            lines.append(
                f"| {t.topic} | `{t.status}` | {t.evidence_count} | {t.rationale} |"
            )
    else:
        lines.append("_Groundability stage did not run._")
    lines.append("")

    # Agent Definition
    lines.append("## 4. Generated Agent Definition (S3)")
    if run_report.agent_definition:
        ad = run_report.agent_definition
        tools_str = ", ".join(f"`{t.name}` ({t.justification})" for t in ad.tools) or "None"
        lines.append(f"- **Name:** `{ad.name}` (v{ad.version}, schema v{ad.schema_version})")
        lines.append(f"- **Model:** `{ad.model}`")
        lines.append(
            f"- **Retrieval:** `chunk_size={ad.chunk_size}`, `overlap={ad.chunk_overlap}`, "
            f"`top_k={ad.top_k}`, `threshold={ad.similarity_threshold}`"
        )
        lines.append(f"- **Tools:** {tools_str}")
        lines.append(f"- **Refusal Policy:** `{ad.refusal_policy}`")
    else:
        lines.append("_No agent definition generated._")
    lines.append("")

    # Evaluation Results
    lines.append("## 5. Evaluation Scorecards (S6)")
    if run_report.scorecards:
        lines.append("| Round | Total | Passed | Failed | Score | Failure Breakdown |")
        lines.append("|---|---|---|---|---|---|")
        for sc in run_report.scorecards:
            cats = ", ".join(f"{k}:{v}" for k, v in sc.by_category.items()) or "-"
            lines.append(
                f"| {sc.round_num} | {sc.total} | {sc.passed} | {sc.failed} | "
                f"{sc.score * 100:.1f}% | {cats} |"
            )
    else:
        lines.append("_No evaluation rounds ran._")
    lines.append("")

    # Optimization Diary
    lines.append("## 6. Optimization Diary (S7)")
    if run_report.patches:
        for p in run_report.patches:
            lines.append(
                f"- **Round {p.round_num}** (`{p.patch_type}` | `{p.failure_category}` | "
                f"accepted={p.accepted}): {p.patch_description} "
                f"(score: {p.score_before * 100:.1f}% -> {p.score_after * 100:.1f}%)"
            )
    else:
        lines.append("_No patches applied._")
    lines.append("")

    # Unresolved Failures
    lines.append("## 7. Unresolved Failures")
    if run_report.unresolved_failures:
        for uf in run_report.unresolved_failures:
            lines.append(
                f"- **[{uf.get('failure_category', 'unknown')}]** {uf.get('question', '')} "
                f"— _{uf.get('details', '')}_"
            )
    else:
        lines.append("_None (or evaluation did not run)._")
    lines.append("")

    # What I Refused and Why
    lines.append("## 8. What I Refused and Why")
    if run_report.refused_and_why:
        for item in run_report.refused_and_why:
            lines.append(f"- {item}")
    else:
        lines.append("_No factory-level refusals triggered._")
    lines.append("")

    # Prose Summary (LLM writes prose only; numbers are injected from data)
    summary_text = run_report.summary
    if not summary_text:
        if run_report.exit_code == 20:
            summary_text = (
                f"Run {run_report.run_id} stopped early with exit code 20 "
                f"({run_report.exit_reason}). No agent was generated."
            )
        else:
            try:
                prompt = (
                    f"Write a brief, honest 3-sentence executive summary of this ForgeAI run. "
                    f"Do NOT invent any numbers or percentages; refer only to the facts given.\n"
                    f"Brief: {run_report.brief}\n"
                    f"Exit reason: {run_report.exit_reason or 'Completed'}\n"
                    f"Final score: {run_report.final_score * 100:.1f}%\n"
                    f"Refusals/flags: {run_report.refused_and_why}"
                )
                summary_text = call_llm(prompt, temperature=0.0).strip()
            except Exception:
                summary_text = (
                    f"Run {run_report.run_id} finished with exit code {run_report.exit_code} "
                    f"({run_report.exit_reason or 'completed'}) and a final score of "
                    f"{run_report.final_score * 100:.1f}%."
                )
        run_report.summary = summary_text

    lines.append("## 9. Summary")
    lines.append(summary_text)
    lines.append("")

    md_content = "\n".join(lines)
    (out_dir / "report.md").write_text(md_content, encoding="utf-8")
    (out_dir / "report.json").write_text(
        run_report.model_dump_json(indent=2), encoding="utf-8"
    )
    return md_content
