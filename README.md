# ForgeAI — The Agent Factory That Refuses To Bluff

ForgeAI takes a one-paragraph brief and a folder of documents and builds a grounded AI agent from them. It tests the agent against those documents using an independent judge, fixes failures on a dev split, scores once on a frozen holdout split, and writes an honest quality report.

Built for the OceanAI Jr. GenAI Engineer Campus Recruitment Assignment.

## Contents

- [What ForgeAI does](#what-forgeai-does)
- [How a run works](#how-a-run-works)
- [Prerequisites and LLM backends](#prerequisites-and-llm-backends)
- [Installation](#installation)
- [Usage](#usage)
- [What a run produces](#what-a-run-produces)
- [The generated agent](#the-generated-agent)
- [Tools available to agents](#tools-available-to-agents)
- [Evaluation and the Doctor](#evaluation-and-the-doctor)
- [Demo runs](#demo-runs-included-in-runs)
- [Project structure](#project-structure)
- [Supported input formats](#supported-input-formats)
- [Testing](#testing)
- [Exit codes](#exit-codes)
- [Configuration](#configuration)
- [Known limitations](#known-limitations)

## What ForgeAI does

```
brief.txt + documents/ ──► ForgeAI ──► working agent + honest scorecard
```

ForgeAI is not a chatbot. It builds chatbots. You describe the agent you want in a paragraph and point ForgeAI at the documents it should know. ForgeAI loads the documents, works out what the agent must answer and must refuse, checks that the documents can support that, builds the agent, writes an exam for it, grades it, repairs it, and reports what happened, including what it could not fix.

## How a run works

A run has eight stages, `S0` to `S8`. They run in order, and each one writes its result into the run ledger that the report is built from.

![ForgeAI Architecture](ForgeAI_Architecture.png)

1. S0, Loader and Format Gate. Routes 10+ file formats, runs CPU ONNX OCR on scanned PDF pages, profiles CSV and XLSX features, and flags empty, corrupt or unsupported files instead of hiding them.
2. S1, Intake Interviewer. Interviews the requester, either interactively or in auto mode, to get the scope, audience, tone, must-answer topics, must-refuse topics and required tools. In auto mode, every field it had to guess is recorded as an inferred field and shown in the report.
3. S2, Scout (Groundability Guard). Checks whether the loaded documents support each requested topic, with an evidence-chunk count and a rationale per topic. If they don't, it halts with exit code 20 and no agent is built.
4. S3, Builder. Generates a declarative `agent_definition.json` with the system prompt, retrieval config, refusal policy and bounded tools.
5. S4, Exam-Maker. Generates 20+ stratified test cases. Each case is checked so that its expected facts appear in the source chunk, and deterministic CSV and missing-value cases are added. The set is then split 70% dev and 30% frozen holdout.
6. S5 and S6, Helper Runtime and Teacher Judge. The Helper runs the agent with chunk citations. The Teacher grades each answer with deterministic checks first, then an LLM judge from a separate model family.
7. S7, Doctor Optimizer. Diagnoses the dominant failure class and applies a targeted patch for up to 3 rounds on the dev split, with rollback if the score doesn't improve. The result is then evaluated once on the frozen holdout split.
8. S8, Scribe. Writes `report.md` and `report.json` from the run ledger.

### Why the numbers can be trusted

- All metrics in the report are computed in Python from the ledger. The LLM writes only the short prose summary and is told not to invent numbers.
- Before rendering, the Scribe checks every scorecard: `total` must equal the number of per-case results, and `passed` must equal the number of cases that actually passed. A mismatch puts an integrity warning at the top of the report.
- The holdout split is never used for tuning. It is scored once, after the Doctor stops.
- The judge comes from a different model family than the agent, so the agent doesn't grade its own homework.

## Prerequisites and LLM backends

- Python 3.10+
- One of two LLM backends:
  - Google Gemini API (cloud): set `GEMINI_API_KEY`. It uses `gemini-2.5-flash`, falling back to `gemini-3.5-flash` and `gemini-2.5-flash-lite`, with `gemma-4-26b-a4b-it` as the judge.
  - Ollama (local or tunneled): install [Ollama](https://ollama.com/) and pull:
    ```bash
    ollama pull qwen3:4b        # Factory & agent model
    ollama pull gemma3:4b       # Cross-family judge model
    ```

## Installation

```bash
cd oceanai
pip install -r requirements.txt
```

## Usage

### Launch the Streamlit web UI (no separate server needed)
```bash
streamlit run streamlit_app.py
```
The UI has three tabs:

- Build Agent: upload or point at documents, write the brief, and watch the stages stream live.
- Chat with Agent: talk to a generated agent and see its citations and structured refusals.
- Inspect Run Reports: open the report and scorecards of any past run.

A sidebar toggle switches between the Gemini API and Ollama (local or Colab tunnel).

### CLI usage
```bash
# Build an agent (auto mode)
python -m forgeai build --brief brief.txt --documents ./docs/ --mode auto

# Build an agent (interactive mode)
python -m forgeai build --brief brief.txt --documents ./docs/ --mode interactive

# Chat with a generated agent
python -m forgeai chat --run-dir runs/<run-id>/

# Re-evaluate an existing agent
python -m forgeai evaluate --run-dir runs/<run-id>/

# View/regenerate the report
python -m forgeai report --run-dir runs/<run-id>/
```

Auto mode never stops to ask questions. It takes the most reasonable reading of the brief and records what it assumed. Interactive mode asks the requester follow-up questions in the terminal.

## What a run produces

Each run gets its own folder under `runs/<run-id>/`. The folder holds the agent definition, the evaluation results, `report.md` and `report.json`.

`report.md` has nine numbered sections, plus a header block with the run ID, timestamp, mode, exit code, dev score and holdout score:

| Section | What it shows |
|---|---|
| Brief | The original brief, quoted |
| 1. Document loading (S0) | Files loaded versus total, total chunks, skipped files, and a per-file table with status, chunk count and notes |
| 2. Requirements (S1) | Scope, audience, tone, must-answer topics, must-refuse topics, and any fields inferred in auto mode |
| 3. Groundability assessment (S2) | Per-topic status, evidence chunk count and rationale, plus a hard flag if the corpus can't support the brief |
| 4. Generated agent definition (S3) | Name, version, model, chunk size, overlap, `top_k`, similarity threshold, tools with justifications, refusal policy |
| 5. Evaluation scorecards (S6) | One row per round: total, passed, failed, score and failure breakdown by category |
| 6. Optimization diary (S7) | Each patch: round, patch type, failure category, whether it was accepted, and the score before and after |
| 7. Unresolved failures | Failures the Doctor could not fix, with the question and the details |
| 8. What I refused and why | Factory-level refusals, such as stopping on an unsupported brief |
| 9. Summary | A short prose summary |

`report.json` holds the same ledger in machine-readable form.

If a run stops early with exit code 20, the report says so plainly and states that no agent was generated.

## The generated agent

The agent is a declarative JSON file, not generated code. `agent_definition.json` records:

- the agent name, version and schema version
- the model it runs on
- the system prompt
- retrieval settings: `chunk_size`, `chunk_overlap`, `top_k` and `similarity_threshold`
- the tools it may call, each with a justification
- the refusal policy

Retrieval is hybrid. BM25 and fastembed (BGE-small, with a TF-IDF fallback) each rank the chunks, and the two rankings are merged with reciprocal rank fusion (RRF). Multi-part questions are decomposed into sub-queries first. Chunks are split on sentence and heading boundaries.

At answer time the Helper retrieves chunks, calls the LLM, repairs malformed JSON, and returns an answer with chunk citations. When the documents don't support an answer, it returns a structured refusal instead of guessing.

## Tools available to agents

The Builder can give an agent any of four bounded tools. The registry lives in `forgeai/tools.py`, and an unknown tool name or bad arguments return an error string instead of raising.

| Tool | Arguments | What it does |
|---|---|---|
| `calculator` | `expression` | Evaluates arithmetic with an AST walker. It allows only numbers, `+ - * / // % **` and unary plus or minus. Division by zero and exponents above 100 are rejected. No `eval`. |
| `csv_lookup` | `file_path`, `column`, `value`, optional `column2`, `value2`, `sort_by`, `descending`, `limit`, `agg` | Streams a CSV file row by row, so large files don't need to fit in memory. It filters by case-insensitive substring on up to two columns, returns the top N rows by a numeric column, or aggregates with `count`, `min`, `max`, `avg` or `sum`. Results are capped at 25 rows. |
| `current_date` | none | Returns today's date with the day of the week. |
| `weather` | `latitude`, `longitude` | Fetches current weather from Open-Meteo. It needs internet access and no API key. |

## Evaluation and the Doctor

### Exam

The Exam-Maker builds 20+ cases that cover answerable questions, questions the documents can't answer, and must-refuse topics. A generated case is kept only if its expected facts really appear in the source chunk it was written from. Deterministic cases for large CSV lookups and missing values are added on top.

The cases are split 70% dev and 30% holdout. Dev cases are used for grading and repair. Holdout cases are scored once at the end.

### Teacher

For every case, the Teacher runs deterministic checks before the LLM judge:

- the answer is valid against the response schema
- refusals happen when they should and not when they shouldn't
- cited chunk IDs exist in the corpus
- the expected facts appear in the answer

The LLM judge then grades the answer. It comes from a different model family than the agent.

### Doctor

When cases fail, the Doctor finds the dominant failure class and applies a patch for that class:

| Failure class | What it means | Typical patch |
|---|---|---|
| `retrieval_miss` | The right chunk was never retrieved | Raise `top_k`, lower the similarity threshold |
| `hallucination` | The answer states things the sources don't support | Add a stricter grounding rule to the prompt, raise the threshold |
| `wrong_refusal` | The agent refused something it could answer | Lower the threshold, raise `top_k`, add guidance to the prompt |
| `prompt_defect` | The system prompt itself is the problem | Rewrite the offending rule |

A patch is kept only if the dev score improves. Otherwise it is rolled back. The loop stops after 3 rounds, when at most one failure is left, when the same failure category comes up twice, or when a round brings no gain. After it stops, the agent is scored once on the holdout split, and the optimization diary in the report lists every patch, accepted or not.

## Demo runs included in `runs/`

| Run ID | Domain / Corpus | Dev Score | Holdout Score | Notes |
|---|---|---|---|---|
| `beece989-55f` | NASA ISS & Exploration (3 PDFs) | 100.0% (14/14) | 100.0% (6/6) | Hybrid retrieval + OCR + sentence-aware chunking |
| `66665725-040` | World Bank EdStats (326 MB CSV + PDFs) | 85.7% (12/14) | 50.0% (3/6) | DuckDB large-CSV handling + `csv_lookup` |
| `e9e13f7f-27e` | WHO Drinking-Water Quality (PDF) | 64.3% (9/14) | 66.7% (4/6) | Cautious refusals documented |

The exams are small: 14 dev cases and 6 holdout cases. One case is worth about 7 points on dev and about 17 on holdout, so treat these scores as rough signals, not precise measurements. Open each run's `report.md` for the failures behind the numbers.

## Project structure

```
oceanai/
├── forgeai/
│   ├── __init__.py        # Package marker
│   ├── __main__.py        # python -m forgeai entry
│   ├── cli.py             # CLI argument parsing
│   ├── schemas.py         # Pydantic models (the data contract)
│   ├── gateway.py         # Gemini API (with fallback/backoff) + streaming Ollama wrapper
│   ├── loader.py          # Multi-format router: PDF (+OCR), CSV/XLSX (+DuckDB), TXT/MD, DOCX, PPTX, HTML, JSON/JSONL
│   ├── retriever.py       # Hybrid BM25 + fastembed (BGE-small / TF-IDF fallback) + RRF + query decomposition
│   ├── tools.py           # Sandboxed tools: calculator, csv_lookup, current_date, weather
│   ├── helper.py          # Agent runtime: citations, tool calls, JSON repair, structured refusals
│   ├── interviewer.py     # S1: Intake interviewer (interactive + auto)
│   ├── scout.py           # S2: Groundability guard
│   ├── builder.py         # S3: Agent definition generator
│   ├── exam_maker.py      # S4: Eval set generator (fact-in-chunk gate + tabular tests)
│   ├── teacher.py         # S6: Judge (deterministic checks + independent LLM judge)
│   ├── doctor.py          # S7: Critic-optimizer (<=3 rounds on dev split)
│   ├── scribe.py          # S8: Honest report renderer (dev + frozen holdout)
│   └── pipeline.py        # Orchestrator: chains S0-S8 with 70/30 dev/holdout split
├── streamlit_app.py       # 3-tab Streamlit UI (Build, Chat, Inspect Reports)
├── tests/
│   └── test_core.py       # 21 deterministic unit tests (no LLM required)
├── runs/                  # Generated & curated demo run artifacts
├── requirements.txt
├── .gitignore
└── README.md
```

## Supported input formats

`loader.py` routes each file by extension and content heuristics, with sentence- and heading-aware chunking. Every file gets a status in the report, so nothing is skipped silently.

| Format | Status | Parser / Strategy |
|---|---|---|
| PDF (text) | Supported | `pypdf` with sentence/heading-aware chunking |
| PDF (scanned / image pages) | Supported | `pypdfium2` + CPU ONNX `rapidocr-onnxruntime` fallback; truly blank PDFs flagged `skipped:no_text_layer` |
| CSV / TSV | Supported | Header auto-detection + feature summary; `DuckDB` out-of-core summary + samples for >5 MB files |
| XLSX | Supported | `openpyxl` multi-sheet streaming + header auto-detection + feature summary (with `MarkItDown` fallback) |
| TXT / Markdown | Supported | `charset-normalizer` encoding detection + disguised-CSV auto-routing |
| DOCX / PPTX | Supported | `MarkItDown` -> structured chunks |
| HTML / HTM | Supported | `MarkItDown` with plain-text fallback (`loaded:degraded`) |
| JSON / JSONL | Supported | Key-path flattening / streaming line-by-line; `DuckDB` for >5 MB files |
| Images / Audio / Unknown | Flagged | Skipped with `skipped:unsupported_format` |

## Testing

The unit tests are deterministic and run offline, with no LLM server:

```bash
python -m unittest discover -s tests -v
```

The 21 tests cover format routing, XLSX header detection, DuckDB loading, sentence chunking, hybrid retrieval decomposition, eval quality gates, pipeline hard stops and sandboxed tools.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Run complete, report available |
| 10 | Completed with warnings (some files skipped, some topics partially supported) |
| 20 | Stopped early: no usable inputs or unsupported brief |
| 30 | Budget exhausted before completing all rounds |
| 40 | Internal integrity failure |

## Configuration

```bash
# Gemini API (Cloud / Live)
export GEMINI_API_KEY="your-api-key"

# Ollama (Local or Tunneled)
export FORGEAI_PROVIDER=ollama
export OLLAMA_HOST=http://localhost:11434

# Optional overrides
export FORGEAI_MODEL=gemini-2.5-flash
export FORGEAI_JUDGE_MODEL=gemma-4-26b-a4b-it
export FORGEAI_TIMEOUT=180
export FORGEAI_THINK=false
```

## Known limitations

- Exams are small, so scores move by several points per case. Results from one run don't predict the next.
- The judge is an LLM, and LLM judges can be wrong. Deterministic checks run first to limit this, but they don't cover everything.
- `csv_lookup` streams one CSV file at a time and matches by substring, so it is not a general query engine.
- The `weather` tool needs internet access.
- The free-tier Gemini API has rate limits, so builds can slow down or fall back to a smaller model.