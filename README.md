# ForgeAI — The Agent Factory That Refuses To Bluff

ForgeAI takes a one-paragraph brief and a folder of documents and builds an AI agent from them. It tests the agent against those documents and writes an honest report on how well it did.

Built for the OceanAI Jr. GenAI Engineer Campus Recruitment Assignment.

## What ForgeAI Does

```
brief.txt + documents/ ──► ForgeAI ──► working agent + honest scorecard
```

ForgeAI is not a chatbot. It builds chatbots, in these steps:

1. Interviews the requester to understand what they need (S1).
2. Checks whether the documents actually support those needs, and flags the gaps (S2).
3. Builds a full agent definition: system prompt, retrieval config and tools (S3).
4. Generates 20+ stratified test cases. Every key fact must appear in its source chunk, and CSV and missing-value cases get deterministic checks (S4).
5. Judges the agent's answers with deterministic checks plus an LLM judge from a different model family (S5–S6).
6. Diagnoses and fixes failures on a 70% dev split, for up to 3 rounds. It then scores once on a frozen 30% holdout split, so the fixes can't overfit (S7).
7. Reports the result honestly (S8). "64.3% dev, 66.7% holdout, and here's why" tells you more than a claim of 100%.

## Prerequisites

- **Python 3.9+**
- **[Ollama](https://ollama.com/)**, installed and running
- At least one model pulled:

```bash
ollama pull qwen3:4b        # Factory brain (interviews, builds, generates)
ollama pull gemma3:4b        # Judge (different family = no self-preference bias)
```

## Installation

```bash
cd oceanai
pip install -r requirements.txt
```

## Usage

### Build an agent (auto mode — for unattended/review runs)
```bash
python -m forgeai build --brief brief.txt --documents ./docs/ --mode auto
```

### Build an agent (interactive — asks you questions)
```bash
python -m forgeai build --brief brief.txt --documents ./docs/ --mode interactive
```

### Chat with a generated agent
```bash
python -m forgeai chat --run-dir runs/<run-id>/
```

### Re-evaluate an existing agent
```bash
python -m forgeai evaluate --run-dir runs/<run-id>/
```

### View/regenerate the report
```bash
python -m forgeai report --run-dir runs/<run-id>/
```

## Project Structure

```
oceanai/
├── forgeai/
│   ├── __init__.py        # Package marker
│   ├── __main__.py        # python -m forgeai entry
│   ├── cli.py             # CLI argument parsing
│   ├── schemas.py         # All Pydantic models (the data contract)
│   ├── gateway.py         # Streaming Ollama LLM wrapper (structured JSON + retries)
│   ├── loader.py          # Multi-format router: PDF, CSV, TXT, MD, DOCX, XLSX, PPTX, HTML, JSON/JSONL
│   ├── retriever.py       # BM25 search over document chunks (heapq top-k)
│   ├── tools.py           # Tool registry: calculator, csv_lookup, date, weather
│   ├── helper.py          # Agent runtime: loads blueprint, answers/refuses with citations
│   ├── interviewer.py     # S1: Intake interviewer (interactive + auto)
│   ├── scout.py           # S2: Groundability guard
│   ├── builder.py         # S3: Agent definition generator
│   ├── exam_maker.py      # S4: Eval set generator (fact-in-chunk gate + tabular tests)
│   ├── teacher.py         # S6: Judge (deterministic checks + independent LLM judge)
│   ├── doctor.py          # S7: Critic-optimizer (<=3 rounds on dev split)
│   ├── scribe.py          # S8: Honest report renderer (dev + frozen holdout)
│   └── pipeline.py        # Orchestrator: chains S0-S8 with dev/holdout split
├── tests/
│   └── test_core.py       # Deterministic unit tests (no LLM required)
├── runs/                  # Generated run artifacts
├── requirements.txt
├── .gitignore
└── README.md
```

## Supported Input Formats

`loader.py` routes each file to a parser by format. It detects the file's encoding and falls back through a chain of simpler parsers when one fails.

| Format | Status | Parser / Strategy |
|--------|--------|-------------------|
| PDF (text) | Supported | `pypdf` (page-level provenance) |
| CSV | Supported | Streaming row chunks; `DuckDB` schema summary + samples for >5 MB files |
| TXT / Markdown | Supported | `charset-normalizer` encoding detection + disguised-CSV auto-routing |
| DOCX / PPTX / XLSX | Supported | `MarkItDown` → clean Markdown chunks |
| HTML / HTM | Supported | `MarkItDown` with plain-text regex fallback (`loaded:degraded`) |
| JSON / JSONL | Supported | Key-path flattening / streaming line-by-line; `DuckDB` for >5 MB files |
| Scanned PDF | Flagged | Skipped with `skipped:no_text_layer` |
| Images / Audio / Unknown | Flagged | Skipped with `skipped:unsupported_format` |

Unsupported files are flagged, never silently ignored. If no file loads, the run stops with exit code 20 and a report explaining why.

## Testing

The unit tests are deterministic and don't need an Ollama server:

```bash
python -m unittest discover -s tests -v
```

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Run complete, report available |
| 10 | Completed with warnings (some files skipped, some topics unsupported) |
| 20 | Stopped early: no usable inputs or unusable brief |
| 30 | Budget exhausted before completing all rounds |
| 40 | Internal integrity failure |

## Configuration

If Ollama isn't running on localhost, set its host:
```bash
export OLLAMA_HOST=http://localhost:11434
```

To override the models or gateway behavior:
```bash
export FORGEAI_MODEL=qwen3:4b
export FORGEAI_JUDGE_MODEL=gemma3:4b
export FORGEAI_TIMEOUT=180
export FORGEAI_THINK=false
```

## Known Limitations

- Requires Ollama running locally (no cloud API support in v1)
- No OCR for scanned PDFs
- Small local models may produce imperfect structured output (gateway retries handle most failures)
- Dense embeddings not included in v1 (BM25-only retrieval)