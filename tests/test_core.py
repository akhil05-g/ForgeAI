"""Core deterministic tests for ForgeAI (no LLM/Ollama required)."""

import json
import tempfile
import unittest
from pathlib import Path

from forgeai import exam_maker, loader, pipeline, tools
from forgeai.retriever import BM25Retriever
from forgeai.schemas import AgentDefinition, Chunk, SCHEMA_VERSION


class TestLoaderAndFormatGate(unittest.TestCase):
    def test_supported_and_unsupported_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "policy.txt").write_text(
                "Shore staff receive 24 days of annual leave per calendar year.",
                encoding="utf-8",
            )
            (root / "parts.csv").write_text(
                "part_id,name,stock\nSP-101,Fuel Filter,12\nSP-102,Oil Pump,4\n",
                encoding="utf-8",
            )
            (root / "binary.xyz").write_bytes(b"binary blob")
            (root / "empty.txt").write_text("   ", encoding="utf-8")

            chunks, report = loader.load_documents(str(root))
            self.assertEqual(report.total_files, 4)
            self.assertEqual(report.loaded_files, 2)
            self.assertEqual(report.skipped_files, 2)
            self.assertGreaterEqual(len(chunks), 3)

            verdicts = {v.filename: v.status for v in report.files}
            self.assertEqual(verdicts["policy.txt"], "loaded")
            self.assertEqual(verdicts["parts.csv"], "loaded")
            self.assertTrue(verdicts["binary.xyz"].startswith("skipped:"))
            self.assertEqual(verdicts["empty.txt"], "skipped:empty")

    def test_missing_directory_flagged(self):
        chunks, report = loader.load_documents("non_existent_dir_xyz")
        self.assertEqual(chunks, [])
        self.assertEqual(report.skipped_files, 1)

    def test_large_csv_uses_summary_and_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "huge.csv"
            lines = ["country,score"] + [f"C{i},{i % 100}" for i in range(2500)]
            csv_path.write_text("\n".join(lines), encoding="utf-8")

            chunks, report = loader.load_documents(tmp)
            self.assertEqual(report.loaded_files, 1)
            self.assertEqual(report.files[0].rows, 2500)
            self.assertLessEqual(len(chunks), 55)
            self.assertTrue(chunks[0].text.startswith("CSV SUMMARY |"))

    def test_json_and_jsonl_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(
                json.dumps({"region": "South Asia", "metrics": {"rate": 58.2}}),
                encoding="utf-8",
            )
            (root / "records.jsonl").write_text(
                json.dumps({"country": "India", "year": 2022})
                + "\n"
                + json.dumps({"country": "Kenya", "year": 2023})
                + "\n",
                encoding="utf-8",
            )
            chunks, report = loader.load_documents(str(root))
            self.assertEqual(report.loaded_files, 2)
            self.assertEqual(report.skipped_files, 0)
            combined = "\n".join(c.text for c in chunks)
            self.assertIn("South Asia", combined)
            self.assertIn("metrics.rate: 58.2", combined)
            self.assertIn("India", combined)
            self.assertIn("Kenya", combined)

    def test_html_and_disguised_csv_in_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "brief.html").write_text(
                "<html><body><h1>Policy</h1><p>Learning poverty target is 2030.</p></body></html>",
                encoding="utf-8",
            )
            (root / "data.txt").write_text(
                "country,code,value\nIndia,IND,56.1\nBrazil,BRA,48.3\n",
                encoding="utf-8",
            )
            chunks, report = loader.load_documents(str(root))
            self.assertEqual(report.loaded_files, 2)
            verdicts = {v.filename: v for v in report.files}
            self.assertIn(verdicts["brief.html"].status, ("loaded", "loaded:degraded"))
            self.assertEqual(verdicts["data.txt"].status, "loaded")
            self.assertEqual(verdicts["data.txt"].rows, 2)
            combined = "\n".join(c.text for c in chunks)
            self.assertIn("Learning poverty target is 2030", combined)
            self.assertIn("country: India", combined)

    def test_duckdb_tabular_loader(self):
        if not loader._HAS_DUCKDB:
            self.skipTest("duckdb not installed")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "big.csv"
            lines = ["country,year,value"] + [f"Country{i},2020,{i * 1.5}" for i in range(100)]
            csv_path.write_text("\n".join(lines), encoding="utf-8")
            chunks, verdict = loader._load_tabular_duckdb(csv_path, "h_duck", "csv")
            self.assertEqual(verdict.status, "loaded")
            self.assertEqual(verdict.rows, 100)
            self.assertTrue(chunks[0].text.startswith("TABULAR SUMMARY |"))


class TestRetriever(unittest.TestCase):
    def test_bm25_ranks_relevant_chunk_first(self):
        chunks = [
            Chunk(
                chunk_id="c1",
                source_file="hr.txt",
                doc_hash="abc",
                text="Annual leave entitlement is 24 days for full-time shore staff.",
            ),
            Chunk(
                chunk_id="c2",
                source_file="spares.csv",
                doc_hash="def",
                text="part_id: SP-101 | name: Fuel Filter | stock: 12",
            ),
        ]
        retriever = BM25Retriever(chunks)
        hits = retriever.search("annual leave shore staff", top_k=2)
        self.assertEqual(hits[0].chunk_id, "c1")

    def test_empty_corpus_returns_empty(self):
        retriever = BM25Retriever([])
        self.assertEqual(retriever.search("anything"), [])


class TestTools(unittest.TestCase):
    def test_calculator_safe_eval(self):
        self.assertEqual(tools.execute_tool("calculator", expression="15 * 4 + 10"), "70")
        err = tools.execute_tool("calculator", expression="__import__('os').system('echo hi')")
        self.assertTrue(err.startswith("Error:"))

    def test_csv_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "catalog.csv"
            csv_path.write_text("sku,desc\nA10,Valve\nB20,Pump\n", encoding="utf-8")
            res = tools.execute_tool(
                "csv_lookup", file_path=str(csv_path), column="sku", value="A10"
            )
            self.assertIn("Valve", res)

    def test_csv_lookup_sort_and_agg(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "stats.csv"
            csv_path.write_text(
                "country,rate\nIndia,74.5\nFinland,99.8\nKenya,81.2\n",
                encoding="utf-8",
            )
            top_res = tools.execute_tool(
                "csv_lookup", file_path=str(csv_path), sort_by="rate", descending=True, limit=1
            )
            self.assertIn("Finland", top_res)
            avg_res = tools.execute_tool(
                "csv_lookup", file_path=str(csv_path), sort_by="rate", agg="avg"
            )
            self.assertIn("avg=", avg_res)

    def test_csv_lookup_two_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "ed.csv"
            csv_path.write_text(
                "country,indicator,val\nIndia,Enrolment,92\nIndia,Literacy,74\n",
                encoding="utf-8",
            )
            res = tools.execute_tool(
                "csv_lookup",
                file_path=str(csv_path),
                column="country",
                value="India",
                column2="indicator",
                value2="Literacy",
            )
            self.assertIn("74", res)
            self.assertNotIn("Enrolment", res)

    def test_current_date(self):
        res = tools.execute_tool("current_date")
        self.assertRegex(res, r"\d{4}-\d{2}-\d{2}")


class TestPipelineHardStops(unittest.TestCase):
    def test_empty_folder_stops_with_exit_20_and_report(self):
        with tempfile.TemporaryDirectory() as doc_tmp, tempfile.TemporaryDirectory() as run_tmp:
            (Path(doc_tmp) / "unsupported.xyz").write_text("hello", encoding="utf-8")
            report, run_dir = pipeline.run_pipeline(
                brief_text="Answer HR questions",
                doc_dir=doc_tmp,
                mode="auto",
                runs_base=run_tmp,
            )
            self.assertEqual(report.exit_code, 20)
            self.assertEqual(report.exit_reason, "NO_USABLE_INPUTS")
            self.assertTrue((run_dir / "report.md").exists())
            self.assertTrue((run_dir / "report.json").exists())

    def test_empty_brief_stops_with_exit_20(self):
        with tempfile.TemporaryDirectory() as doc_tmp, tempfile.TemporaryDirectory() as run_tmp:
            report, run_dir = pipeline.run_pipeline(
                brief_text="   ",
                doc_dir=doc_tmp,
                mode="auto",
                runs_base=run_tmp,
            )
            self.assertEqual(report.exit_code, 20)
            self.assertEqual(report.exit_reason, "BRIEF_UNUSABLE")
            self.assertTrue((run_dir / "report.md").exists())


class TestSchemaVersion(unittest.TestCase):
    def test_default_schema_version(self):
        ad = AgentDefinition()
        self.assertEqual(ad.schema_version, SCHEMA_VERSION)


class TestExamMakerQualityGates(unittest.TestCase):
    def test_parse_cases_drops_ungrounded_facts(self):
        c1 = Chunk(
            chunk_id="c1",
            source_file="notes.txt",
            doc_hash="h1",
            text="Azerbaijan data source note: UN Population Division.",
        )
        chunk_map = {"c1": c1}
        retriever = BM25Retriever([c1])
        raw = {
            "cases": [
                {
                    "question": "What is Azerbaijan's total population?",
                    "case_type": "answerable",
                    "expected_facts": ["9,762,274"],
                    "source_chunks": ["c1"],
                    "expected_behavior": "answer",
                },
                {
                    "question": "What is the data source for Azerbaijan?",
                    "case_type": "answerable",
                    "expected_facts": ["UN Population Division"],
                    "source_chunks": ["c1"],
                    "expected_behavior": "answer",
                },
            ]
        }
        parsed = exam_maker._parse_cases(raw, chunk_map, retriever)
        self.assertEqual(len(parsed), 1)
        self.assertIn("data source", parsed[0].question.lower())

    def test_generate_tabular_cases_answer_and_missing_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sample.csv"
            csv_path.write_text(
                "Country,Indicator,2015,2016\n"
                "Australia,Literacy,,\n"
                "Azerbaijan,Population,9649341,9762274\n",
                encoding="utf-8",
            )
            chunks = [
                Chunk(
                    chunk_id="sum1",
                    source_file="sample.csv",
                    doc_hash="h0",
                    row=0,
                    text=f"CSV SUMMARY | file=sample.csv | path={csv_path.resolve()} | total_rows=2",
                ),
                Chunk(
                    chunk_id="r2",
                    source_file="sample.csv",
                    doc_hash="h0",
                    row=2,
                    text="Country: Azerbaijan | Indicator: Population | 2015: 9649341 | 2016: 9762274",
                ),
            ]
            cases = exam_maker._generate_tabular_cases(chunks, max_answerable=2, max_missing=1)
            ans_cases = [c for c in cases if c.expected_behavior == "answer"]
            ref_cases = [c for c in cases if c.expected_behavior == "refuse"]
            self.assertEqual(len(ans_cases), 1)
            self.assertEqual(ans_cases[0].expected_facts, ["9762274"])
            self.assertEqual(len(ref_cases), 1)
            self.assertIn("Australia", ref_cases[0].question)


class TestUpgradedLoaderRetrieverTools(unittest.TestCase):
    def test_xlsx_header_detection_and_csv_lookup(self):
        import openpyxl

        with tempfile.TemporaryDirectory() as tmp:
            xlsx_path = Path(tmp) / "student_marks.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Marks"
            ws.append(["School Portal Term Report 2026"])  # Title banner row
            ws.append(["Student", "Subject", "Marks"])     # Real header row
            ws.append(["Aarav", "Math", 95])
            ws.append(["Diya", "Science", 88])
            wb.save(str(xlsx_path))

            chunks, report = loader.load_documents(tmp)
            self.assertEqual(report.loaded_files, 1)
            self.assertTrue(any("CSV SUMMARY" in c.text and "features=" in c.text for c in chunks))
            self.assertTrue(any("Student: Aarav" in c.text and "Marks: 95" in c.text for c in chunks))

            lookup = tools.csv_lookup(
                file_path=str(xlsx_path), column="Student", value="Aarav"
            )
            self.assertIn("Math", lookup)
            self.assertIn("95", lookup)

    def test_sentence_boundary_chunking_no_midword_cut(self):
        text = (
            "International Space Station research improves life on Earth. "
            "Astronauts study microgravity effects on human bone density. "
            "Water recycling systems recover over ninety percent of moisture."
        )
        chunks = loader._chunk_text(text, "iss.pdf", "h1", chunk_size=130, chunk_overlap=20)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].text.endswith("."))

    def test_hybrid_retriever_decomposition_and_range(self):
        chunks = [
            Chunk(source_file="a.pdf", doc_hash="h1", text="ISS solar arrays generate 120 kilowatts of electrical power."),
            Chunk(source_file="b.pdf", doc_hash="h2", text="Crew water recovery system recycles 98 percent of water."),
            Chunk(source_file="c.pdf", doc_hash="h3", text="Microgravity protein crystal growth aids drug discovery."),
            Chunk(source_file="d.pdf", doc_hash="h4", text="Orbital altitude averages 400 kilometers above Earth."),
            Chunk(source_file="e.pdf", doc_hash="h5", text="Thermal control radiators reject excess cabin heat."),
        ]
        retriever = BM25Retriever(chunks, use_dense=False)
        hits = retriever.search_with_scores("solar arrays power and water recovery system", top_k=3)
        self.assertGreaterEqual(len(hits), 2)
        for _, score in hits:
            self.assertGreater(score, 0.0)
            self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
