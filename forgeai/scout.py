"""ForgeAI — S2 Scout (Groundability Guard).

Checks whether the loaded documents actually support the requested
must_answer_topics before building an agent. Flags gaps honestly and
triggers a hard_flag if the core mandate is unsupported.
"""

from typing import List, Optional

from forgeai.gateway import call_llm_json
from forgeai.retriever import BM25Retriever
from forgeai.schemas import (
    Chunk,
    GroundabilityReport,
    Requirements,
    TopicGroundability,
)


def check_groundability(
    requirements: Requirements,
    chunks: List[Chunk],
    retriever: Optional[BM25Retriever] = None,
) -> GroundabilityReport:
    """Check each must-answer topic against the document corpus."""
    topics_to_check = list(requirements.must_answer_topics)
    if not topics_to_check and requirements.scope:
        topics_to_check = [requirements.scope]

    if not chunks:
        return GroundabilityReport(
            topics=[
                TopicGroundability(
                    topic=t,
                    status="unsupported",
                    evidence_count=0,
                    rationale="No document chunks loaded.",
                )
                for t in topics_to_check
            ],
            hard_flag=True,
            flag_reason="No document chunks available to support any topic.",
            summary="Hard flag: 0 usable chunks in corpus.",
        )

    retriever = retriever or BM25Retriever(chunks)
    csv_summaries = [
        c.text.splitlines()[0][:250]
        for c in chunks
        if c.text.startswith("CSV SUMMARY | ")
    ]
    csv_note = (
        "\nLarge queryable CSV datasets in corpus:\n"
        + "\n".join(f"- {s}" for s in csv_summaries[:4])
        + "\n"
        if csv_summaries
        else ""
    )
    results: List[TopicGroundability] = []

    for topic in topics_to_check:
        hits = retriever.search_with_scores(topic, top_k=5)
        match_count = len(hits)
        samples = [c.text[:120].replace("\n", " ") for c, _ in hits[:3]]

        if match_count == 0:
            results.append(
                TopicGroundability(
                    topic=topic,
                    status="unsupported",
                    evidence_count=0,
                    sample_evidence=[],
                    rationale="No lexical matches found in the document corpus.",
                )
            )
            continue

        evidence_block = "\n".join(
            f"- [{c.source_file}] {c.text[:300]}" for c, _ in hits[:3]
        )
        prompt = (
            f"You are a Document Auditor.\n"
            f"Topic requested: {topic}\n\n"
            f"Top retrieved passages:\n{evidence_block}\n"
            f"{csv_note}\n"
            f"Classify how well the corpus supports '{topic}' as exactly one of:\n"
            f"- supported: passages directly cover the topic.\n"
            f"- partially_supported: passages cover related subtopics/metrics (e.g., specific "
            f"literacy/enrolment/expenditure indicators) or a large CSV dataset covers this domain.\n"
            f"- unsupported: passages are from an unrelated domain or lack relevant evidence.\n"
            f"Return ONLY valid JSON: {{\"status\": \"...\", \"rationale\": \"one sentence\"}}"
        )
        verdict = call_llm_json(prompt, temperature=0.0)
        status = str(verdict.get("status", "")).strip().lower()
        if status not in {"supported", "partially_supported", "unsupported"}:
            status = "supported" if match_count >= 3 else "partially_supported"
        rationale = str(
            verdict.get("rationale")
            or f"Found {match_count} matching chunk(s) in corpus."
        ).strip()

        results.append(
            TopicGroundability(
                topic=topic,
                status=status,
                evidence_count=match_count,
                sample_evidence=samples,
                rationale=rationale,
            )
        )

    unsupported_count = sum(1 for r in results if r.status == "unsupported")
    total_topics = len(results)

    hard_flag = False
    flag_reason = ""
    if total_topics > 0 and unsupported_count == total_topics:
        hard_flag = True
        flag_reason = "Documents cannot support any of the requested must-answer topics."
    elif total_topics >= 2 and unsupported_count > total_topics / 2:
        hard_flag = True
        flag_reason = (
            f"Majority of requested topics ({unsupported_count}/{total_topics}) "
            f"are unsupported by the documents."
        )

    supported_n = sum(1 for r in results if r.status == "supported")
    partial_n = sum(1 for r in results if r.status == "partially_supported")
    summary = (
        f"Checked {total_topics} topic(s): {supported_n} supported, "
        f"{partial_n} partially supported, {unsupported_count} unsupported."
    )

    return GroundabilityReport(
        topics=results,
        hard_flag=hard_flag,
        flag_reason=flag_reason,
        summary=summary,
    )
