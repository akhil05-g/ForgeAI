"""ForgeAI — S0 Loader & Format Gate.

Multi-format document loader with router pattern.
Supports: PDF, CSV, TXT, MD, DOCX, XLSX, PPTX, HTML, JSON, JSONL.
Routes each file to the best parser with fallback chains.
Flags unsupported, empty, scanned (no text layer), or corrupt files honestly.
"""

import csv
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pypdf import PdfReader

from forgeai.schemas import Chunk, FileVerdict, LoadReport

logger = logging.getLogger(__name__)

# ── Format groups ────────────────────────────────────────────
SUPPORTED_TEXT_EXTS = {".txt", ".md"}
SUPPORTED_PDF_EXTS = {".pdf"}
SUPPORTED_CSV_EXTS = {".csv"}
SUPPORTED_MARKITDOWN_EXTS = {".docx", ".pptx", ".html", ".htm", ".xlsx"}
SUPPORTED_JSON_EXTS = {".json", ".jsonl"}
ALL_SUPPORTED_EXTS = (
    SUPPORTED_TEXT_EXTS | SUPPORTED_PDF_EXTS | SUPPORTED_CSV_EXTS
    | SUPPORTED_MARKITDOWN_EXTS | SUPPORTED_JSON_EXTS
)

LARGE_CSV_ROW_THRESHOLD = 2000
LARGE_CSV_SAMPLE_CHUNKS = 50
LARGE_TABULAR_BYTES = 5 * 1024 * 1024  # 5 MB threshold for DuckDB path

# ── Optional-import flags ────────────────────────────────────
_HAS_MARKITDOWN = False
_HAS_DUCKDB = False
_HAS_CHARSET_NORMALIZER = False
_HAS_OPENPYXL = False
_HAS_PYPDFIUM2 = False
_HAS_RAPIDOCR = False
_OCR_ENGINE = None

try:
    from markitdown import MarkItDown  # type: ignore
    _HAS_MARKITDOWN = True
except ImportError:
    pass

try:
    import duckdb  # type: ignore
    _HAS_DUCKDB = True
except ImportError:
    pass

try:
    import charset_normalizer  # type: ignore
    _HAS_CHARSET_NORMALIZER = True
except ImportError:
    pass

try:
    import openpyxl  # type: ignore
    _HAS_OPENPYXL = True
except ImportError:
    pass

try:
    import pypdfium2 as pdfium  # type: ignore
    _HAS_PYPDFIUM2 = True
except ImportError:
    pass

try:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore
    _HAS_RAPIDOCR = True
except ImportError:
    pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None and _HAS_RAPIDOCR:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _ocr_pdf_page(path: Path, page_index: int) -> str:
    """Render a PDF page to an image and run CPU ONNX OCR when text layer is missing."""
    if not (_HAS_PYPDFIUM2 and _HAS_RAPIDOCR):
        return ""
    try:
        import numpy as np  # type: ignore

        doc = pdfium.PdfDocument(str(path))
        page = doc[page_index]
        bitmap = page.render(scale=2.0)
        pil_img = bitmap.to_pil()
        img_arr = np.array(pil_img)
        page.close()
        doc.close()

        engine = _get_ocr_engine()
        if engine is None:
            return ""
        result, _ = engine(img_arr)
        if not result:
            return ""
        lines = [item[1].strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
        return "\n".join(lines)
    except Exception as exc:
        logger.debug("OCR failed on %s page %d: %s", path.name, page_index + 1, exc)
        return ""


_HEADING_LINE_RE = re.compile(
    r"^(?:#{1,4}\s+.+|(?:\d+(?:\.\d+)*|Section\s+\d+|Article\s+\d+)[\s.:-]+.{3,80}|[A-Z][A-Z0-9\s,&/-]{4,60})$"
)


def _find_snap_end(text: str, start: int, max_end: int) -> int:
    """Snap chunk end to a paragraph, sentence, or word boundary inside the tail 40%."""
    if max_end >= len(text):
        return len(text)
    min_snap = start + int((max_end - start) * 0.60)
    window = text[min_snap:max_end]
    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
        pos = window.rfind(sep)
        if pos != -1:
            return min_snap + pos + (1 if sep == " " else len(sep.rstrip()))
    return max_end


def _detect_heading_before(text: str, pos: int) -> str:
    """Find the nearest heading line before pos."""
    prefix = text[:pos]
    for raw_line in reversed(prefix.splitlines()[-12:]):
        line = raw_line.strip()
        if line and _HEADING_LINE_RE.match(line):
            return line.lstrip("# ").strip()[:80]
    return ""


def _chunk_text(
    text: str,
    source_file: str,
    doc_hash: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    page: Optional[int] = None,
) -> List[Chunk]:
    """Split text into sentence/heading-aware overlapping chunks with provenance."""
    if not text or not text.strip():
        return []

    chunk_size = max(100, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))

    chunks: List[Chunk] = []
    n = len(text)
    start = 0
    while start < n:
        raw_end = min(start + chunk_size, n)
        end = _find_snap_end(text, start, raw_end)
        if end <= start:
            end = raw_end
        snippet = text[start:end].strip()
        if snippet:
            heading = _detect_heading_before(text, start)
            if heading and heading.lower() not in snippet[:100].lower():
                snippet = f"[{heading}]\n{snippet}"
            chunks.append(
                Chunk(
                    source_file=source_file,
                    doc_hash=doc_hash,
                    page=page,
                    text=snippet,
                    char_start=start,
                    char_end=end,
                )
            )
        if end >= n:
            break
        next_start = max(start + 1, end - chunk_overlap)
        # Snap next_start forward to a word boundary if mid-word
        if next_start < n and next_start > 0 and not text[next_start - 1].isspace():
            ws = text.find(" ", next_start, min(n, next_start + 30))
            if ws != -1:
                next_start = ws + 1
        start = next_start
    return chunks


def _load_pdf(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    try:
        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
        if total_pages == 0:
            return [], FileVerdict(
                filename=path.name,
                status="skipped:empty",
                pages=0,
                error="PDF has 0 pages",
            )

        chunks: List[Chunk] = []
        pages_with_text = 0
        for idx, page_obj in enumerate(reader.pages, start=1):
            try:
                page_text = page_obj.extract_text() or ""
            except Exception:
                page_text = ""

            # OCR fallback for scanned/image-heavy PDF pages
            if len(page_text.strip()) < 40:
                ocr_text = _ocr_pdf_page(path, idx - 1)
                if len(ocr_text.strip()) > len(page_text.strip()):
                    page_text = (page_text.strip() + "\n" + ocr_text.strip()).strip()

            if page_text.strip():
                pages_with_text += 1
                chunks.extend(
                    _chunk_text(
                        page_text,
                        source_file=path.name,
                        doc_hash=doc_hash,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        page=idx,
                    )
                )

        if pages_with_text == 0:
            return [], FileVerdict(
                filename=path.name,
                status="skipped:no_text_layer",
                pages=total_pages,
                error="No extractable text found (scanned/image PDF and OCR yielded no text)",
            )

        return chunks, FileVerdict(
            filename=path.name,
            status="loaded",
            pages=total_pages,
            chunks=len(chunks),
        )
    except Exception as exc:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=str(exc),
        )


def _build_tabular_summary(
    path: Path,
    fieldnames: List[str],
    row_count: int,
    numeric_stats: Dict[str, List[float]],
    cat_samples: Dict[str, List[str]],
    sheet_name: Optional[str] = None,
) -> str:
    """Build a rich, feature-aware summary chunk for CSV/XLSX datasets."""
    feat_parts: List[str] = []
    for col in fieldnames[:20]:
        nums = numeric_stats.get(col)
        if nums:
            feat_parts.append(
                f"{col}[num: min={min(nums):.4g}, max={max(nums):.4g}, avg={sum(nums)/len(nums):.4g}]"
            )
        else:
            cats = cat_samples.get(col)
            if cats:
                feat_parts.append(f"{col}[e.g. {', '.join(cats[:4])}]")
            else:
                feat_parts.append(col)
    sheet_tag = f" | sheet={sheet_name}" if sheet_name else ""
    features_line = f" | features={'; '.join(feat_parts)}" if feat_parts else ""
    return (
        f"CSV SUMMARY | file={path.name}{sheet_tag} | path={path.resolve()} | "
        f"total_rows={row_count} | columns={', '.join(fieldnames)}{features_line}\n"
        f"Note: Tabular dataset ({row_count} rows). Use csv_lookup with "
        f"file_path='{path.resolve()}' for exact filtering, sorting, or aggregation."
    )


def _detect_header_index(rows: List[List[Any]]) -> int:
    """Find the best header row index among leading rows (skips title banners/blanks)."""
    best_idx = 0
    best_score = -1
    for idx, row in enumerate(rows[:15]):
        non_empty = [str(c).strip() for c in row if c is not None and str(c).strip()]
        if len(non_empty) < 2:
            continue
        str_like = sum(
            1 for v in non_empty
            if not v.replace(".", "", 1).replace("-", "", 1).isdigit()
        )
        score = len(non_empty) * 2 + str_like
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _normalize_headers(raw_headers: List[Any]) -> List[str]:
    seen: Dict[str, int] = {}
    out: List[str] = []
    for idx, h in enumerate(raw_headers):
        name = str(h).strip() if h is not None and str(h).strip() else f"column_{idx + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        out.append(name)
    return out


def _load_csv(path: Path, doc_hash: str) -> Tuple[List[Chunk], FileVerdict]:
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            raw_reader = csv.reader(f)
            lead_rows: List[List[str]] = []
            for _ in range(15):
                try:
                    lead_rows.append(next(raw_reader))
                except StopIteration:
                    break
            if not lead_rows:
                return [], FileVerdict(
                    filename=path.name,
                    status="skipped:empty",
                    rows=0,
                    error="CSV is empty",
                )
            hdr_idx = _detect_header_index(lead_rows)
            fieldnames = _normalize_headers(lead_rows[hdr_idx])
            if not fieldnames:
                return [], FileVerdict(
                    filename=path.name,
                    status="skipped:empty",
                    rows=0,
                    error="CSV has no header row",
                )

            def _iter_rows():
                for r in lead_rows[hdr_idx + 1 :]:
                    yield r
                for r in raw_reader:
                    yield r

            chunks: List[Chunk] = []
            sample_rows: List[Tuple[int, str]] = []
            numeric_stats: Dict[str, List[float]] = {}
            cat_samples: Dict[str, List[str]] = {}
            cat_seen: Dict[str, set] = {}
            row_count = 0
            large_mode = False

            for idx, raw_row in enumerate(_iter_rows(), start=1):
                if not any(str(c).strip() for c in raw_row):
                    continue
                row_count += 1
                parts: List[str] = []
                for col_i, col_name in enumerate(fieldnames):
                    val = str(raw_row[col_i]).strip() if col_i < len(raw_row) else ""
                    if not val:
                        continue
                    parts.append(f"{col_name}: {val}")
                    if row_count <= 500:
                        try:
                            num_v = float(val.replace(",", ""))
                            numeric_stats.setdefault(col_name, []).append(num_v)
                        except ValueError:
                            s = cat_seen.setdefault(col_name, set())
                            if len(s) < 6 and len(val) <= 60 and val not in s:
                                s.add(val)
                                cat_samples.setdefault(col_name, []).append(val)

                row_text = " | ".join(parts).strip()
                if not row_text:
                    continue

                if not large_mode:
                    if row_count <= LARGE_CSV_ROW_THRESHOLD:
                        chunks.append(
                            Chunk(
                                source_file=path.name,
                                doc_hash=doc_hash,
                                row=idx,
                                text=row_text[:800],
                                char_start=0,
                                char_end=min(len(row_text), 800),
                            )
                        )
                    else:
                        large_mode = True
                        step = max(1, len(chunks) // 25)
                        sample_rows = [
                            (c.row or 0, c.text) for c in chunks[::step][:25]
                        ]
                        chunks = []
                else:
                    if len(sample_rows) < LARGE_CSV_SAMPLE_CHUNKS and (
                        row_count % 5000 == 0 or len(sample_rows) < 30
                    ):
                        sample_rows.append((idx, row_text[:800]))

        if row_count == 0 or (not large_mode and not chunks):
            return [], FileVerdict(
                filename=path.name,
                status="skipped:empty",
                rows=row_count,
                error="CSV contains no data rows",
            )

        summary_text = _build_tabular_summary(
            path, fieldnames, row_count, numeric_stats, cat_samples
        )
        summary_chunk = Chunk(
            source_file=path.name,
            doc_hash=doc_hash,
            row=0,
            text=summary_text,
            char_start=0,
            char_end=len(summary_text),
        )

        if large_mode:
            final_chunks: List[Chunk] = [summary_chunk]
            for r_idx, r_text in sample_rows[:LARGE_CSV_SAMPLE_CHUNKS]:
                final_chunks.append(
                    Chunk(
                        source_file=path.name,
                        doc_hash=doc_hash,
                        row=r_idx,
                        text=r_text,
                        char_start=0,
                        char_end=len(r_text),
                    )
                )
            return final_chunks, FileVerdict(
                filename=path.name,
                status="loaded",
                rows=row_count,
                chunks=len(final_chunks),
            )

        all_csv_chunks = [summary_chunk] + chunks
        return all_csv_chunks, FileVerdict(
            filename=path.name,
            status="loaded",
            rows=row_count,
            chunks=len(all_csv_chunks),
        )
    except Exception as exc:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=str(exc),
        )


def _load_xlsx(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    """Structured multi-sheet XLSX loader with header detection and feature summaries."""
    if not _HAS_OPENPYXL:
        return _load_markitdown(path, doc_hash, chunk_size, chunk_overlap)

    try:
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        all_chunks: List[Chunk] = []
        total_rows = 0

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=True)
            lead_rows: List[List[Any]] = []
            for _ in range(15):
                try:
                    lead_rows.append(list(next(rows_iter)))
                except StopIteration:
                    break
            if not lead_rows:
                continue

            hdr_idx = _detect_header_index(lead_rows)
            fieldnames = _normalize_headers(lead_rows[hdr_idx])

            def _iter_sheet_rows():
                for r in lead_rows[hdr_idx + 1 :]:
                    yield r
                for r in rows_iter:
                    yield list(r)

            sheet_chunks: List[Chunk] = []
            numeric_stats: Dict[str, List[float]] = {}
            cat_samples: Dict[str, List[str]] = {}
            cat_seen: Dict[str, set] = {}
            sheet_rows = 0

            for idx, raw_row in enumerate(_iter_sheet_rows(), start=1):
                if not any(c is not None and str(c).strip() for c in raw_row):
                    continue
                sheet_rows += 1
                total_rows += 1
                parts: List[str] = []
                for col_i, col_name in enumerate(fieldnames):
                    raw_val = raw_row[col_i] if col_i < len(raw_row) else None
                    val = str(raw_val).strip() if raw_val is not None else ""
                    if not val:
                        continue
                    parts.append(f"{col_name}: {val}")
                    if sheet_rows <= 500:
                        try:
                            num_v = float(val.replace(",", ""))
                            numeric_stats.setdefault(col_name, []).append(num_v)
                        except ValueError:
                            s = cat_seen.setdefault(col_name, set())
                            if len(s) < 6 and len(val) <= 60 and val not in s:
                                s.add(val)
                                cat_samples.setdefault(col_name, []).append(val)

                row_text = " | ".join(parts).strip()
                if not row_text:
                    continue
                prefixed = f"Sheet={sheet_name} | {row_text}" if len(wb.sheetnames) > 1 else row_text
                if sheet_rows <= LARGE_CSV_ROW_THRESHOLD:
                    sheet_chunks.append(
                        Chunk(
                            source_file=path.name,
                            doc_hash=doc_hash,
                            row=idx,
                            text=prefixed[:800],
                            char_start=0,
                            char_end=min(len(prefixed), 800),
                        )
                    )

            if sheet_rows > 0:
                summary_text = _build_tabular_summary(
                    path,
                    fieldnames,
                    sheet_rows,
                    numeric_stats,
                    cat_samples,
                    sheet_name=sheet_name if len(wb.sheetnames) > 1 else None,
                )
                all_chunks.append(
                    Chunk(
                        source_file=path.name,
                        doc_hash=doc_hash,
                        row=0,
                        text=summary_text,
                        char_start=0,
                        char_end=len(summary_text),
                    )
                )
                all_chunks.extend(sheet_chunks[:LARGE_CSV_SAMPLE_CHUNKS] if sheet_rows > LARGE_CSV_ROW_THRESHOLD else sheet_chunks)

        wb.close()
        if not all_chunks:
            return [], FileVerdict(
                filename=path.name,
                status="skipped:empty",
                rows=0,
                error="XLSX workbook contains no usable data rows",
            )
        return all_chunks, FileVerdict(
            filename=path.name,
            status="loaded",
            rows=total_rows,
            chunks=len(all_chunks),
        )
    except Exception as exc:
        logger.warning("openpyxl failed for %s (%s), falling back to MarkItDown", path.name, exc)
        return _load_markitdown(path, doc_hash, chunk_size, chunk_overlap)


def _load_text(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    try:
        content = _read_text_robust(path)
        if not content.strip():
            return [], FileVerdict(
                filename=path.name,
                status="skipped:empty",
                error="File is empty",
            )
        chunks = _chunk_text(
            content,
            source_file=path.name,
            doc_hash=doc_hash,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return chunks, FileVerdict(
            filename=path.name,
            status="loaded",
            chunks=len(chunks),
        )
    except Exception as exc:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=str(exc),
        )


# ── New format loaders ───────────────────────────────────────

def _read_text_robust(path: Path) -> str:
    """Read a text file with robust encoding detection.

    Uses charset-normalizer if available, falls back to utf-8 with replace.
    """
    if _HAS_CHARSET_NORMALIZER:
        raw = path.read_bytes()
        result = charset_normalizer.from_bytes(raw).best()
        if result is not None:
            return str(result)
    return path.read_text(encoding="utf-8", errors="replace")


def _load_markitdown(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    """Load DOCX, PPTX, HTML, XLSX via MarkItDown → Markdown → chunks.

    Falls back to plain text read for HTML files if MarkItDown is unavailable.
    """
    ext = path.suffix.lower()

    if _HAS_MARKITDOWN:
        try:
            md = MarkItDown()
            result = md.convert(str(path))
            content = result.text_content or ""
            if not content.strip():
                return [], FileVerdict(
                    filename=path.name,
                    status="skipped:empty",
                    error=f"MarkItDown returned no text for {ext}",
                )
            # Sanity: check for garbled output (too many replacement chars)
            if content.count("\ufffd") > len(content) * 0.1:
                logger.warning(
                    "%s: MarkItDown output has >10%% replacement chars, may be garbled",
                    path.name,
                )
            chunks = _chunk_text(
                content,
                source_file=path.name,
                doc_hash=doc_hash,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return chunks, FileVerdict(
                filename=path.name,
                status="loaded",
                chunks=len(chunks),
            )
        except Exception as exc:
            logger.warning("MarkItDown failed for %s: %s", path.name, exc)
            # Fall through to fallback below

    # Fallback: for HTML we can try plain text read
    if ext in {".html", ".htm"}:
        try:
            content = _read_text_robust(path)
            # Strip HTML tags with a simple approach
            import re
            content = re.sub(r"<[^>]+>", " ", content)
            content = re.sub(r"\s+", " ", content).strip()
            if not content:
                return [], FileVerdict(
                    filename=path.name,
                    status="skipped:empty",
                    error="HTML file has no text content",
                )
            chunks = _chunk_text(
                content,
                source_file=path.name,
                doc_hash=doc_hash,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return chunks, FileVerdict(
                filename=path.name,
                status="loaded:degraded",
                chunks=len(chunks),
                error="Loaded via plain-text fallback (install markitdown for better parsing)",
            )
        except Exception as exc2:
            return [], FileVerdict(
                filename=path.name,
                status="skipped:corrupt",
                error=f"MarkItDown unavailable, plain-text fallback also failed: {exc2}",
            )

    # For binary formats (DOCX, PPTX, XLSX) without MarkItDown, we can't read them
    return [], FileVerdict(
        filename=path.name,
        status="skipped:missing_parser",
        error=f"Install markitdown to load {ext} files: pip install markitdown",
    )


def _load_json(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    """Load a JSON file. Small files get flattened + chunked; large files use DuckDB if available."""
    file_size = path.stat().st_size

    # Large JSON → DuckDB summary (if available)
    if file_size > LARGE_TABULAR_BYTES and _HAS_DUCKDB:
        return _load_tabular_duckdb(path, doc_hash, "json")

    try:
        content = _read_text_robust(path)
        data = json.loads(content)
        flat_text = _flatten_json(data, path.name)
        if not flat_text.strip():
            return [], FileVerdict(
                filename=path.name,
                status="skipped:empty",
                error="JSON file has no text content",
            )
        chunks = _chunk_text(
            flat_text,
            source_file=path.name,
            doc_hash=doc_hash,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return chunks, FileVerdict(
            filename=path.name,
            status="loaded",
            chunks=len(chunks),
        )
    except json.JSONDecodeError as exc:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=f"Invalid JSON: {exc}",
        )
    except Exception as exc:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=str(exc),
        )


def _load_jsonl(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    """Load a JSONL file line by line, streaming for memory safety."""
    file_size = path.stat().st_size

    # Large JSONL → DuckDB
    if file_size > LARGE_TABULAR_BYTES and _HAS_DUCKDB:
        return _load_tabular_duckdb(path, doc_hash, "jsonl")

    try:
        chunks: List[Chunk] = []
        line_count = 0
        error_lines = 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                line_count += 1
                try:
                    obj = json.loads(line)
                    flat = _flatten_json(obj, path.name, prefix=f"L{line_num}")
                    if flat.strip():
                        chunks.append(
                            Chunk(
                                source_file=path.name,
                                doc_hash=doc_hash,
                                row=line_num,
                                text=flat[:800],
                                char_start=0,
                                char_end=min(len(flat), 800),
                            )
                        )
                except json.JSONDecodeError:
                    error_lines += 1
                    continue

        if not chunks:
            return [], FileVerdict(
                filename=path.name,
                status="skipped:empty",
                error=f"JSONL: {line_count} lines, {error_lines} parse errors, 0 usable",
            )

        status = "loaded"
        error_msg = None
        if error_lines > 0:
            status = "loaded:degraded"
            error_msg = f"{error_lines}/{line_count} lines had JSON parse errors"

        return chunks, FileVerdict(
            filename=path.name,
            status=status,
            rows=line_count,
            chunks=len(chunks),
            error=error_msg,
        )
    except Exception as exc:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=str(exc),
        )


def _flatten_json(data: Any, filename: str, prefix: str = "") -> str:
    """Flatten a JSON object into key: value lines for chunking.

    Preserves key paths so the model knows the structure.
    """
    lines: List[str] = []
    _flatten_recurse(data, prefix, lines, depth=0, max_depth=8)
    return "\n".join(lines)


def _flatten_recurse(
    obj: Any, path: str, lines: List[str], depth: int, max_depth: int
) -> None:
    if depth > max_depth:
        lines.append(f"{path}: [nested too deep]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{path}.{k}" if path else str(k)
            _flatten_recurse(v, child_path, lines, depth + 1, max_depth)
    elif isinstance(obj, list):
        if len(obj) == 0:
            lines.append(f"{path}: []")
        elif len(obj) <= 5:
            for i, item in enumerate(obj):
                _flatten_recurse(item, f"{path}[{i}]", lines, depth + 1, max_depth)
        else:
            # For large arrays, show first 3 and last 1 to keep context manageable
            for i in range(3):
                _flatten_recurse(obj[i], f"{path}[{i}]", lines, depth + 1, max_depth)
            lines.append(f"{path}: ... ({len(obj)} items total)")
            _flatten_recurse(obj[-1], f"{path}[{len(obj)-1}]", lines, depth + 1, max_depth)
    else:
        val = str(obj).strip()
        if val:
            lines.append(f"{path}: {val}")


def _load_tabular_duckdb(
    path: Path, doc_hash: str, fmt: str
) -> Tuple[List[Chunk], FileVerdict]:
    """Use DuckDB to generate a schema summary + sample rows for large tabular files.

    Works for CSV, JSON, JSONL, Parquet. The agent can then use csv_lookup
    or a future SQL tool for exact queries.
    """
    if not _HAS_DUCKDB:
        return [], FileVerdict(
            filename=path.name,
            status="skipped:missing_parser",
            error=f"Install duckdb for large {fmt} files: pip install duckdb",
        )

    try:
        conn = duckdb.connect(":memory:")
        escaped = str(path.resolve()).replace("'", "''")

        # Pick the right DuckDB reader
        if fmt in ("json", "jsonl"):
            read_fn = f"read_json_auto('{escaped}')"
        elif fmt == "csv":
            read_fn = f"read_csv_auto('{escaped}')"
        elif fmt == "parquet":
            read_fn = f"read_parquet('{escaped}')"
        else:
            read_fn = f"read_csv_auto('{escaped}')"

        # Get row count and column info
        count_row = conn.execute(f"SELECT COUNT(*) FROM {read_fn}").fetchone()
        row_count = count_row[0] if count_row else 0

        cols_result = conn.execute(
            f"DESCRIBE SELECT * FROM {read_fn}"
        ).fetchall()
        col_info = [f"{c[0]} ({c[1]})" for c in cols_result]
        col_names = [c[0] for c in cols_result]

        # Sample rows evenly spaced
        sample_rows = conn.execute(
            f"SELECT * FROM {read_fn} USING SAMPLE 20"
        ).fetchall()

        conn.close()

        # Build summary chunk
        summary_text = (
            f"TABULAR SUMMARY | file={path.name} | path={path.resolve()} | "
            f"format={fmt} | total_rows={row_count} | "
            f"columns={', '.join(col_info)}\n"
            f"Note: Large {fmt.upper()} dataset ({row_count} rows). "
            f"Use csv_lookup with file_path='{path.resolve()}' for exact queries."
        )

        chunks: List[Chunk] = [
            Chunk(
                source_file=path.name,
                doc_hash=doc_hash,
                row=0,
                text=summary_text,
                char_start=0,
                char_end=len(summary_text),
            )
        ]

        # Add sample rows as chunks
        for i, row_data in enumerate(sample_rows):
            parts = [
                f"{col_names[j]}: {row_data[j]}"
                for j in range(len(col_names))
                if row_data[j] is not None and str(row_data[j]).strip()
            ]
            row_text = " | ".join(parts)
            if row_text:
                chunks.append(
                    Chunk(
                        source_file=path.name,
                        doc_hash=doc_hash,
                        row=i + 1,
                        text=row_text[:800],
                        char_start=0,
                        char_end=min(len(row_text), 800),
                    )
                )

        return chunks, FileVerdict(
            filename=path.name,
            status="loaded",
            rows=row_count,
            chunks=len(chunks),
        )
    except Exception as exc:
        if fmt == "csv":
            logger.warning("DuckDB failed for %s (%s), falling back to CSV reader", path.name, exc)
            return _load_csv(path, doc_hash)
        return [], FileVerdict(
            filename=path.name,
            status="skipped:corrupt",
            error=f"DuckDB failed: {exc}",
        )


def _detect_csv_disguised_as_txt(path: Path) -> bool:
    """Check if a .txt file is actually CSV/TSV data."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            first_lines = [f.readline() for _ in range(5)]
        # Heuristic: if most lines have same number of commas or tabs, it's tabular
        for sep in [",", "\t"]:
            counts = [line.count(sep) for line in first_lines if line.strip()]
            if len(counts) >= 2 and counts[0] >= 2 and len(set(counts)) == 1:
                return True
        return False
    except Exception:
        return False


# ── Main router ──────────────────────────────────────────────

def _route_file(
    path: Path, doc_hash: str, chunk_size: int, chunk_overlap: int
) -> Tuple[List[Chunk], FileVerdict]:
    """Route a file to the best loader based on extension and content heuristics."""
    ext = path.suffix.lower()
    file_size = path.stat().st_size

    # PDF — pypdf (already reliable)
    if ext in SUPPORTED_PDF_EXTS:
        return _load_pdf(path, doc_hash, chunk_size, chunk_overlap)

    # CSV — existing loader (with large-CSV DuckDB upgrade for >5MB)
    if ext in SUPPORTED_CSV_EXTS:
        if file_size > LARGE_TABULAR_BYTES and _HAS_DUCKDB:
            return _load_tabular_duckdb(path, doc_hash, "csv")
        return _load_csv(path, doc_hash)

    # Text files — check if disguised CSV first
    if ext in SUPPORTED_TEXT_EXTS:
        if _detect_csv_disguised_as_txt(path):
            logger.info("%s looks like CSV data, routing to CSV loader", path.name)
            return _load_csv(path, doc_hash)
        return _load_text(path, doc_hash, chunk_size, chunk_overlap)

    # XLSX — structured multi-sheet tabular loader (falls back to MarkItDown)
    if ext == ".xlsx":
        return _load_xlsx(path, doc_hash, chunk_size, chunk_overlap)

    # DOCX, PPTX, HTML — MarkItDown
    if ext in SUPPORTED_MARKITDOWN_EXTS:
        return _load_markitdown(path, doc_hash, chunk_size, chunk_overlap)

    # JSON / JSONL
    if ext == ".json":
        return _load_json(path, doc_hash, chunk_size, chunk_overlap)
    if ext == ".jsonl":
        return _load_jsonl(path, doc_hash, chunk_size, chunk_overlap)

    # Unsupported format
    supported_list = ", ".join(sorted(ALL_SUPPORTED_EXTS))
    return [], FileVerdict(
        filename=path.name,
        status="skipped:unsupported_format",
        error=f"Extension '{ext or '(none)'}' not supported. Supported: {supported_list}",
    )


def load_documents(
    doc_dir: str, chunk_size: int = 500, chunk_overlap: int = 50
) -> Tuple[List[Chunk], LoadReport]:
    """Load all supported docs from directory. Returns (chunks, report)."""
    root = Path(doc_dir)
    if not root.exists() or not root.is_dir():
        return [], LoadReport(
            files=[
                FileVerdict(
                    filename=str(doc_dir),
                    status="skipped:corrupt",
                    error="Document directory does not exist or is not a directory",
                )
            ],
            total_files=1,
            skipped_files=1,
        )

    all_chunks: List[Chunk] = []
    verdicts: List[FileVerdict] = []

    entries = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.name.lower(),
    )

    for path in entries:
        if path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        try:
            doc_hash = _sha256_file(path)
        except Exception as exc:
            verdicts.append(
                FileVerdict(
                    filename=path.name,
                    status="skipped:corrupt",
                    error=str(exc),
                )
            )
            continue

        chunks, verdict = _route_file(path, doc_hash, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)
        verdicts.append(verdict)

    loaded_count = sum(
        1 for v in verdicts if v.status in ("loaded", "loaded:degraded")
    )
    skipped_count = len(verdicts) - loaded_count

    report = LoadReport(
        files=verdicts,
        total_chunks=len(all_chunks),
        total_files=len(verdicts),
        loaded_files=loaded_count,
        skipped_files=skipped_count,
    )
    return all_chunks, report
