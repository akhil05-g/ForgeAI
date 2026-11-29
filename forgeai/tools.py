"""ForgeAI — Tool Registry.

Provides 4 bounded, safe tools for generated agents:
- calculator (AST-based safe math)
- csv_lookup (exact/substring CSV row lookup)
- current_date (today's date)
- weather (open-meteo keyless API)
"""

import ast
import csv
import datetime
import heapq
import operator
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculator(expression: str = "") -> str:
    """Safely evaluate a mathematical expression using AST."""
    if not expression or not str(expression).strip():
        return "Error: Empty expression"
    try:
        tree = ast.parse(str(expression).strip(), mode="eval")
        result = _eval_ast_node(tree)
        if result.is_integer():
            return str(int(result))
        return f"{result:.6g}"
    except Exception as exc:
        return f"Error: {exc}"


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _iter_tabular_rows(path: Path) -> Tuple[List[str], Any]:
    """Yield normalized dict rows for .csv, .tsv, or .xlsx files."""
    ext = path.suffix.lower()
    if ext == ".xlsx":
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        # Collect headers from the first non-empty sheet
        all_rows: List[Dict[str, Any]] = []
        headers: List[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            raw_rows = [list(r) for r in ws.iter_rows(values_only=True)]
            if not raw_rows:
                continue
            # Find first row with >=2 non-empty cells as header
            hdr_idx = 0
            for idx, r in enumerate(raw_rows[:15]):
                non_empty = [c for c in r if c is not None and str(c).strip()]
                if len(non_empty) >= 2:
                    hdr_idx = idx
                    break
            sheet_headers = [
                str(c).strip() if c is not None and str(c).strip() else f"column_{i+1}"
                for i, c in enumerate(raw_rows[hdr_idx])
            ]
            if not headers:
                headers = sheet_headers
            for r in raw_rows[hdr_idx + 1 :]:
                if not any(c is not None and str(c).strip() for c in r):
                    continue
                row_dict = {
                    sheet_headers[i]: (r[i] if i < len(r) else None)
                    for i in range(len(sheet_headers))
                }
                if len(wb.sheetnames) > 1:
                    row_dict["_sheet"] = sheet_name
                all_rows.append(row_dict)
        wb.close()
        if len(wb.sheetnames) > 1 and headers and "_sheet" not in headers:
            headers = ["_sheet"] + headers
        return headers, iter(all_rows)

    delimiter = "\t" if ext == ".tsv" else ","
    f = open(path, "r", encoding="utf-8-sig", errors="replace", newline="")
    reader = csv.DictReader(f, delimiter=delimiter)
    fieldnames = [c for c in (reader.fieldnames or []) if c]

    def _gen():
        try:
            for r in reader:
                yield r
        finally:
            f.close()

    return fieldnames, _gen()


def csv_lookup(
    file_path: str = "",
    column: str = "",
    value: str = "",
    column2: str = "",
    value2: str = "",
    sort_by: str = "",
    descending: bool = True,
    limit: int = 10,
    agg: str = "",
) -> str:
    """Streaming CSV/TSV/XLSX search, numeric sorting, and aggregation."""
    if not file_path:
        return "Error: file_path is required"
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return f"Error: Tabular file not found: {file_path}"

    try:
        cap = max(1, min(25, int(limit)))
    except (TypeError, ValueError):
        cap = 10

    agg_mode = str(agg or "").strip().lower()
    if agg_mode and agg_mode not in {"count", "min", "max", "avg", "sum"}:
        return f"Error: Unsupported agg '{agg}'. Use count, min, max, avg, or sum."

    try:
        fieldnames, row_iter = _iter_tabular_rows(path)
        if not fieldnames:
            return "Error: Tabular file has no headers"
        col_map = {c.lower().strip(): c for c in fieldnames if c}

        filter_col = None
        if column and str(column).strip():
            filter_col = col_map.get(column.lower().strip())
            if not filter_col:
                return f"Error: Column '{column}' not found. Available: {', '.join(fieldnames)}"

        filter_col2 = None
        if column2 and str(column2).strip():
            filter_col2 = col_map.get(column2.lower().strip())
            if not filter_col2:
                return f"Error: Column '{column2}' not found. Available: {', '.join(fieldnames)}"

        sort_col = None
        if sort_by and str(sort_by).strip():
            sort_col = col_map.get(sort_by.lower().strip())
            if not sort_col:
                return f"Error: sort_by column '{sort_by}' not found. Available: {', '.join(fieldnames)}"

        needle = str(value or "").lower().strip()
        needle2 = str(value2 or "").lower().strip()
        if not filter_col and not filter_col2 and not sort_col and not agg_mode:
            return "Error: Provide column+value, sort_by, or agg"

        matches: List[str] = []
        heap_items: List[Tuple[float, int, str]] = []
        agg_count = 0
        agg_sum = 0.0
        agg_min: Optional[float] = None
        agg_max: Optional[float] = None
        target_num_col = sort_col or filter_col

        for idx, row in enumerate(row_iter, start=1):
            if filter_col and needle:
                cell = str(row.get(filter_col, "") or "")
                if needle not in cell.lower():
                    continue
            if filter_col2 and needle2:
                cell2 = str(row.get(filter_col2, "") or "")
                if needle2 not in cell2.lower():
                    continue

            row_str = " | ".join(
                f"{k}: {v}" for k, v in row.items() if k and v is not None and str(v).strip()
            )

            if agg_mode:
                if agg_mode == "count":
                    agg_count += 1
                elif target_num_col:
                    num = _to_float(row.get(target_num_col))
                    if num is not None:
                        agg_count += 1
                        agg_sum += num
                        agg_min = num if agg_min is None else min(agg_min, num)
                        agg_max = num if agg_max is None else max(agg_max, num)
                continue

            if sort_col:
                num = _to_float(row.get(sort_col))
                if num is None:
                    continue
                key = num if descending else -num
                entry = (key, idx, f"Row {idx}: {row_str}")
                if len(heap_items) < cap:
                    heapq.heappush(heap_items, entry)
                elif entry > heap_items[0]:
                    heapq.heapreplace(heap_items, entry)
            else:
                matches.append(f"Row {idx}: {row_str}")
                if len(matches) >= cap:
                    break

        if agg_mode:
            if agg_mode == "count":
                return f"count={agg_count}"
            if agg_count == 0:
                return f"No numeric values found in '{target_num_col}'."
            if agg_mode == "sum":
                return f"sum={agg_sum:.6g} (count={agg_count})"
            if agg_mode == "min":
                return f"min={agg_min:.6g} (count={agg_count})"
            if agg_mode == "max":
                return f"max={agg_max:.6g} (count={agg_count})"
            return f"avg={agg_sum / agg_count:.6g} (count={agg_count})"

        if sort_col:
            if not heap_items:
                return f"No numeric rows matched in '{sort_col}'."
            ordered = sorted(heap_items, key=lambda x: x[0], reverse=True)
            return "\n".join(item[2] for item in ordered)

        if not matches:
            return f"No rows matched '{value}' in column '{filter_col}'."
        return "\n".join(matches)
    except Exception as exc:
        return f"Error: {exc}"


def current_date() -> str:
    """Return today's date with day of week."""
    today = datetime.date.today()
    return today.strftime("%Y-%m-%d (%A)")


def weather(latitude: float = 0.0, longitude: float = 0.0) -> str:
    """Fetch current weather from Open-Meteo (no API key required)."""
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return "Error: latitude and longitude must be numbers"

    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&current_weather=true"
    )
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        cw = data.get("current_weather", {})
        if not cw:
            return "Error: Weather data unavailable for these coordinates"
        return (
            f"Temperature: {cw.get('temperature')}°C, "
            f"Windspeed: {cw.get('windspeed')} km/h, "
            f"Weather code: {cw.get('weathercode')}"
        )
    except Exception:
        return "Error: Weather service unavailable"


TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "calculator": {
        "name": "calculator",
        "description": "Safely evaluate arithmetic expressions (args: expression).",
        "function": calculator,
    },
    "csv_lookup": {
        "name": "csv_lookup",
        "description": (
            "Search, sort, or aggregate a CSV file (args: file_path, column, value, "
            "optional column2, value2, sort_by, descending, limit, agg='count|min|max|avg|sum')."
        ),
        "function": csv_lookup,
    },
    "current_date": {
        "name": "current_date",
        "description": "Get today's current date and day of the week (no args).",
        "function": current_date,
    },
    "weather": {
        "name": "weather",
        "description": "Get current weather for latitude and longitude via Open-Meteo (args: latitude, longitude).",
        "function": weather,
    },
}


def execute_tool(name: str, **kwargs: Any) -> str:
    """Execute a registered tool. Returns result as string."""
    entry = TOOL_REGISTRY.get(name)
    if not entry:
        return f"Error: Unknown tool '{name}'"
    func: Callable[..., str] = entry["function"]
    try:
        return str(func(**kwargs))
    except TypeError as exc:
        return f"Error: Invalid arguments for '{name}': {exc}"
    except Exception as exc:
        return f"Error executing '{name}': {exc}"


def get_tool_descriptions() -> List[Dict[str, str]]:
    """Return list of {"name": str, "description": str} for all tools."""
    return [
        {"name": k, "description": v["description"]}
        for k, v in TOOL_REGISTRY.items()
    ]


def get_available_tool_names() -> List[str]:
    """Return list of tool names."""
    return list(TOOL_REGISTRY.keys())
