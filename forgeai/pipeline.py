"""ForgeAI — Main Orchestration Pipeline.

Chains stages S0 -> S8 sequentially, persists all artifacts to runs/<run_id>/,
handles hard flags honestly with structured exit codes, and always produces a report.
"""

import json
import sys
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from forgeai import builder, doctor, exam_maker, interviewer, loader, scout, scribe, teacher
from forgeai.helper import HelperRuntime
from forgeai.retriever import BM25Retriever
from forgeai.schemas import PatchRecord, RunReport, Scorecard


def _log(msg: str) -> None:
    print(f"[PIPELINE] {msg}", file=sys.stderr)


def _save_json(path: Path, data) -> None:
    if hasattr(data, "model_dump_json"):
        path.write_text(data.model_dump_json(indent=2), encoding="utf-8")
    else:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_pipeline(
    brief_text: str,
    doc_dir: str,
    mode: str = "auto",
    max_rounds: int = 3,
    runs_base: str = "runs",
) -> Tuple[RunReport, Path]:
    """Run the complete ForgeAI pipeline. Returns (RunReport, run_dir)."""
    run_id = str(uuid.uuid4())[:12]
    run_dir = Path(runs_base) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "brief.txt").write_text(brief_text, encoding="utf-8")
    (run_dir / "meta.json").write_text(
        json.dumps({"doc_dir": str(Path(doc_dir).resolve()), "mode": mode}, indent=2),
        encoding="utf-8",
    )

    report = RunReport(run_id=run_id, brief=brief_text, mode=mode)

    try:
        if not brief_text or not brief_text.strip():
            report.exit_code = 20
            report.exit_reason = "BRIEF_UNUSABLE"
            report.refused_and_why.append("Brief was empty; cannot determine agent requirements.")
            scribe.generate_report(report, str(run_dir))
            return report, run_dir

        # S0: Loader & Format Gate
        _log("Stage S0: Loader & Format Gate...")
        chunks, load_report = loader.load_documents(doc_dir)
        report.load_report = load_report
        _save_json(run_dir / "load_report.json", load_report)

        for fv in load_report.files:
            if fv.status != "loaded":
                report.refused_and_why.append(
                    f"Skipped file '{fv.filename}' ({fv.status}): {fv.error or ''}"
                )

        if not chunks:
            report.exit_code = 20
            report.exit_reason = "NO_USABLE_INPUTS"
            report.refused_and_why.append(
                "Zero usable document chunks loaded; refusing to fabricate an agent."
            )
            scribe.generate_report(report, str(run_dir))
            return report, run_dir

        # Save chunks for chat/evaluate replay and build shared BM25 index once
        with open(run_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(c.model_dump_json() + "\n")
        shared_retriever = BM25Retriever(chunks)

        # S1: Intake Interviewer
        _log("Stage S1: Intake Interviewer...")
        requirements = interviewer.run_interview(brief_text, chunks, mode=mode)
        report.requirements = requirements
        _save_json(run_dir / "requirements.json", requirements)

        # S2: Scout (Groundability Guard)
        _log("Stage S2: Scout (Groundability Guard)...")
        groundability = scout.check_groundability(
            requirements, chunks, retriever=shared_retriever
        )
        report.groundability = groundability
        _save_json(run_dir / "groundability.json", groundability)

        for t in groundability.topics:
            if t.status == "unsupported":
                report.refused_and_why.append(
                    f"Topic '{t.topic}' marked unsupported: {t.rationale}"
                )

        if groundability.hard_flag:
            report.exit_code = 20
            report.exit_reason = "UNSUPPORTED_BRIEF"
            report.refused_and_why.append(f"Hard flag: {groundability.flag_reason}")
            scribe.generate_report(report, str(run_dir))
            return report, run_dir

        # S3: Builder
        _log("Stage S3: Builder...")
        agent_def = builder.build_agent(requirements, groundability, chunks)
        report.agent_definition = agent_def
        _save_json(run_dir / "agent_definition.json", agent_def)

        # S4: Exam-Maker
        _log("Stage S4: Exam-Maker...")
        eval_cases, gen_prompt = exam_maker.generate_eval_set(
            requirements, chunks, agent_def, retriever=shared_retriever
        )
        with open(run_dir / "eval_set.jsonl", "w", encoding="utf-8") as f:
            for case in eval_cases:
                f.write(case.model_dump_json() + "\n")
        (run_dir / "generation_prompt.txt").write_text(gen_prompt, encoding="utf-8")

        # Stratified dev (~70%) / frozen holdout (~30%) split so Doctor cannot overfit
        if len(eval_cases) >= 8:
            dev_cases = [c for i, c in enumerate(eval_cases) if i % 3 != 2]
            holdout_cases = [c for i, c in enumerate(eval_cases) if i % 3 == 2]
        else:
            dev_cases = eval_cases
            holdout_cases = []

        # S5 + S6: Initial Evaluation (Round 0) on dev split
        _log(
            f"Stage S5+S6: Evaluating initial agent (Round 0 on {len(dev_cases)} dev cases, "
            f"{len(holdout_cases)} frozen holdout)..."
        )
        helper = HelperRuntime(agent_def, chunks, retriever=shared_retriever)
        sc0 = teacher.evaluate(
            dev_cases, helper, chunks, round_num=0, retriever=shared_retriever
        )
        report.scorecards.append(sc0)
        _save_json(run_dir / "scorecard_round_0.json", sc0)

        current_def = agent_def
        current_sc = sc0
        prev_dominant: Optional[str] = None

        # S7: Doctor Loop (max_rounds) on dev split only
        for rnd in range(1, max_rounds + 1):
            if current_sc.score >= 1.0:
                _log("Score reached 100%; stopping optimization loop.")
                break

            _log(f"Stage S7: Doctor Round {rnd}/{max_rounds}...")
            candidate_def, patch = doctor.optimize(
                current_def,
                current_sc,
                chunks,
                dev_cases,
                round_num=rnd,
                prev_dominant_category=prev_dominant,
            )

            if not patch.accepted:
                report.patches.append(patch)
                _log(f"Doctor stopped early: {patch.patch_description}")
                break

            prev_dominant = patch.failure_category
            candidate_helper = HelperRuntime(
                candidate_def, chunks, retriever=shared_retriever
            )
            new_sc = teacher.evaluate(
                dev_cases,
                candidate_helper,
                chunks,
                round_num=rnd,
                retriever=shared_retriever,
            )
            patch.score_after = new_sc.score

            # Regression gate: keep patch only if score improved or held without regressing
            regressed = [
                c_old.case_id
                for c_old, c_new in zip(current_sc.per_case, new_sc.per_case)
                if c_old.passed and not c_new.passed
            ]
            patch.regressed_cases = regressed

            if new_sc.score <= current_sc.score:
                patch.accepted = False
                report.patches.append(patch)
                _save_json(run_dir / f"scorecard_round_{rnd}.json", new_sc)
                _log(
                    f"Round {rnd} did not improve score "
                    f"({current_sc.score:.2f} -> {new_sc.score:.2f}); stopping."
                )
                break

            current_def = candidate_def
            current_sc = new_sc
            report.agent_definition = current_def
            report.scorecards.append(new_sc)
            report.patches.append(patch)
            _save_json(run_dir / "agent_definition.json", current_def)
            _save_json(run_dir / f"scorecard_round_{rnd}.json", new_sc)

        _save_json(
            run_dir / "patches.json",
            [p.model_dump() for p in report.patches],
        )

        report.final_score = current_sc.score

        # Evaluate final agent once on the frozen holdout split
        if holdout_cases:
            _log(f"Evaluating final agent on {len(holdout_cases)} frozen holdout cases...")
            final_helper = HelperRuntime(
                current_def, chunks, retriever=shared_retriever
            )
            holdout_sc = teacher.evaluate(
                holdout_cases,
                final_helper,
                chunks,
                round_num=99,
                retriever=shared_retriever,
            )
            report.holdout_score = holdout_sc.score
            report.holdout_passed = holdout_sc.passed
            report.holdout_total = holdout_sc.total
            _save_json(run_dir / "scorecard_holdout.json", holdout_sc)

        report.unresolved_failures = [
            {
                "case_id": c.case_id,
                "question": c.question,
                "failure_category": c.failure_category,
                "details": c.details,
            }
            for c in current_sc.per_case
            if not c.passed
        ]

        has_warnings = (
            load_report.skipped_files > 0
            or any(t.status != "supported" for t in groundability.topics)
        )
        report.exit_code = 10 if has_warnings else 0
        report.exit_reason = "COMPLETED_WITH_WARNINGS" if has_warnings else "OK"

    except Exception as exc:
        _log(f"Pipeline error: {exc}")
        report.exit_code = 40
        report.exit_reason = f"INTERNAL_ERROR: {exc}"
        report.refused_and_why.append(f"Pipeline aborted due to internal error: {exc}")

    # S8: Scribe
    _log("Stage S8: Scribe generating final report...")
    scribe.generate_report(report, str(run_dir))
    return report, run_dir
