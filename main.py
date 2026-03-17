from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import uuid
import base64
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="PO Digitizer V2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
sessions: dict = {}
SESSION_TTL = 3600  # 1 hour

_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-6"


def _get_client() -> anthropic.Anthropic:
    if not _api_key:
        raise HTTPException(400, "Anthropic API key not set. Please enter it in the Settings panel.")
    return anthropic.Anthropic(api_key=_api_key)


# ---------------------------------------------------------------------------
# System prompt — raw extraction with auto-detected columns
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a meticulous document digitization expert specializing in Indian invoices and purchase orders. Your accuracy must be 100%.

CRITICAL RULES FOR READING INVOICES:

**COLUMN DETECTION:**
1. First, identify ALL column headers in the document exactly as they appear.
2. Return the column names in the "columns" array in left-to-right order.

**ROW ALIGNMENT — MOST IMPORTANT:**
3. Read each row LEFT to RIGHT, one at a time. NEVER mix data between rows.
4. Before moving to the next row, verify ALL columns for the current row are captured.
5. Use the S.No / serial number column as your anchor — each S.No = one row.
6. If a row wraps to multiple lines, keep all data in the same output row.

**QUANTITY EXTRACTION:**
7. The "Quantity" column may be labeled "Qty", "Quantity", "Qty Ordered", "Order Qty" etc.
8. Quantity ALWAYS includes BOTH the number AND the unit. Extract exactly as written.
   Examples: "8.000 KG", "5 BTL", "12 POUCH", "30 KG", "4 PCS", "0.200 KG"
9. Common unit abbreviations on Indian invoices:
   - KG = Kilogram (can be fractional like 0.200 KG)
   - PCS = Pieces (individual items or packets)
   - BTL = Bottle
   - PKT = Packet
   - POUCH = Pouch
   - TIN = Tin / Can
   - CAN = Can
   - LTR / L = Litre
   - GM / GMS = Grams
   - BOX = Box
   - DOZ = Dozen
10. NEVER change the unit. If the invoice says "8.000 KG", output "8.000 KG" not "8 KG" or "1 PCS".
11. Read the EXACT number from the quantity column, including decimal places (e.g., 8.000, 0.200).

**NUMBER ACCURACY:**
12. All numbers must be EXACT — double-check quantities, unit prices, amounts.
13. Cross-verify: Quantity_number × Rate should approximately equal Amount for each row.
    If they don't match, re-read the row more carefully.
14. Preserve original codes, HSN/SAC codes, part numbers exactly as written.

**GST HANDLING:**
15. GST Rate is listed separately and is NOT included in the Amount column.
16. Amount = Quantity_number × Rate (before GST).

**GENERAL RULES:**
17. Extract EVERY line item — never skip rows, even partial ones.
18. If the document spans multiple pages, combine all line items into one list.
19. Dates: keep the original format. If ambiguous, use YYYY-MM-DD.
20. If a value is unclear, include it with your best reading and flag it in low_confidence_cells.

You MUST return valid JSON only. No markdown code fences, no extra text."""


# ---------------------------------------------------------------------------
# Helpers — reused from V1
# ---------------------------------------------------------------------------

def cleanup_sessions():
    now = time.time()
    expired = [sid for sid, s in sessions.items() if now - s["created_at"] > SESSION_TTL]
    for sid in expired:
        del sessions[sid]


# Claude's limit is 5MB for the base64 string. Base64 inflates ~33%, so
# raw bytes must be under ~3.75 MB.  We use 3.7 MB as the raw-byte ceiling.
MAX_RAW_BYTES = 3_700_000


def _compress_image(file_bytes: bytes) -> tuple[bytes, str]:
    """Compress an image to fit within Claude's size limit while preserving
    text readability.

    Strategy: prefer higher quality with moderate resize over low quality at
    full resolution — this keeps table text sharp and readable.
    """
    from PIL import Image, ImageFilter

    img = Image.open(io.BytesIO(file_bytes))
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    # Step 1: Try PNG first for text-heavy documents
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    if buf.tell() <= MAX_RAW_BYTES:
        return buf.getvalue(), "image/png"

    # Step 2: High-quality JPEG at full resolution
    for quality in (92, 85, 78):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        if buf.tell() <= MAX_RAW_BYTES:
            return buf.getvalue(), "image/jpeg"

    # Step 3: Scale down gently, keeping quality HIGH for text readability
    for scale in (0.85, 0.7, 0.55):
        resized = img.resize(
            (int(img.width * scale), int(img.height * scale)),
            Image.LANCZOS,
        )
        resized = resized.filter(ImageFilter.SHARPEN)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=85, optimize=True)
        if buf.tell() <= MAX_RAW_BYTES:
            return buf.getvalue(), "image/jpeg"

    # Step 4: Last resort — more aggressive resize
    resized = img.resize((int(img.width * 0.4), int(img.height * 0.4)), Image.LANCZOS)
    resized = resized.filter(ImageFilter.SHARPEN)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=75, optimize=True)
    return buf.getvalue(), "image/jpeg"


def encode_image(file_bytes: bytes, content_type: Optional[str]) -> tuple[str, str]:
    """Base-64 encode an image for Claude Vision, compressing if needed."""
    if len(file_bytes) > MAX_RAW_BYTES:
        file_bytes, content_type = _compress_image(file_bytes)

    b64 = base64.standard_b64encode(file_bytes).decode("utf-8")
    media_map = {
        "image/jpeg": "image/jpeg",
        "image/jpg": "image/jpeg",
        "image/png": "image/png",
        "image/webp": "image/webp",
        "image/gif": "image/gif",
        "image/tiff": "image/jpeg",
        "image/bmp": "image/jpeg",
    }
    media_type = media_map.get(content_type or "", "image/jpeg")
    return b64, media_type


def _parse_number(val: str) -> float | None:
    """Try to parse a number from a string like '8,280.00', '0.200', '5%'."""
    if not val:
        return None
    val = str(val).strip().replace(",", "").replace("%", "")
    # Strip unit suffixes like ' KG', ' PCS' etc.
    val = re.sub(r"\s*[A-Za-z]+\s*$", "", val).strip()
    try:
        return float(val)
    except ValueError:
        return None


def _parse_qty_number(val: str) -> float | None:
    """Parse just the numeric part from a quantity like '8.000 KG' or '5 BTL'."""
    if not val:
        return None
    val = str(val).strip().replace(",", "")
    m = re.match(r"([0-9]*\.?[0-9]+)", val)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _is_percentage_column(rows: list[dict], col: str) -> bool:
    """Check if a column's values look like percentages (e.g., '5%', '18%', '0%')."""
    pct_count = 0
    total = 0
    for row in rows[:20]:  # Check first 20 rows
        val = str(row.get(col, "")).strip()
        if not val:
            continue
        total += 1
        if "%" in val:
            pct_count += 1
        else:
            num = _parse_number(val)
            if num is not None and num <= 28:  # GST rates are 0, 5, 12, 18, 28
                pct_count += 1
    return total > 0 and pct_count / total > 0.7


def validate_math(rows: list[dict], columns: list[str]) -> list[dict]:
    """Check Qty x Rate ~ Amount for each row. Return list of mismatches.

    Uses fuzzy column name matching to find Quantity, Rate, Amount columns.
    Distinguishes unit-price Rate from GST Rate by checking column values.
    """
    qty_col = rate_col = amt_col = sno_col = name_col = None
    rate_candidates = []
    for c in columns:
        cl = c.lower().strip()
        if any(k in cl for k in ("qty", "quantity")):
            qty_col = c
        elif any(k in cl for k in ("rate", "unit price", "price", "mrp")):
            rate_candidates.append(c)
        elif any(k in cl for k in ("amount", "total", "value")) and "gst" not in cl and "tax" not in cl:
            amt_col = c
        elif any(k in cl for k in ("s.no", "sno", "sr", "serial", "sl", "si no")):
            sno_col = c
        elif any(k in cl for k in ("item", "name", "description", "particular", "goods")):
            name_col = c

    # Pick the Rate column that has actual unit prices, not GST percentages
    for c in rate_candidates:
        cl = c.lower().strip()
        if "gst" in cl or "tax" in cl:
            continue  # Skip columns explicitly named GST/Tax
        if not _is_percentage_column(rows, c):
            rate_col = c
            break
    # Fallback: if all candidates look like percentages, pick the first non-GST one
    if not rate_col:
        for c in rate_candidates:
            cl = c.lower().strip()
            if "gst" not in cl and "tax" not in cl:
                rate_col = c
                break

    if not (qty_col and rate_col and amt_col):
        return []

    mismatches = []
    for i, row in enumerate(rows):
        qty_num = _parse_qty_number(str(row.get(qty_col, "")))
        rate_num = _parse_number(str(row.get(rate_col, "")))
        amt_num = _parse_number(str(row.get(amt_col, "")))

        if qty_num is None or rate_num is None or amt_num is None:
            continue
        if qty_num == 0 or rate_num == 0:
            continue

        expected = qty_num * rate_num
        tolerance = max(abs(amt_num) * 0.02, 1.0)  # 2% or 1 unit

        if abs(expected - amt_num) > tolerance:
            sno = row.get(sno_col, str(i + 1)) if sno_col else str(i + 1)
            item = row.get(name_col, "Unknown") if name_col else "Unknown"
            correct_qty = round(amt_num / rate_num, 3) if rate_num else None
            mismatches.append({
                "row_index": i,
                "sno": sno,
                "item": item,
                "qty_found": row.get(qty_col, ""),
                "rate": row.get(rate_col, ""),
                "amount": row.get(amt_col, ""),
                "expected_amount": f"{expected:,.2f}",
                "suggested_qty": correct_qty,
                "qty_col": qty_col,
            })

    return mismatches


def strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers if present."""
    text = text.strip()
    if text.startswith("```"):
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1:]
    if text.endswith("```"):
        text = text[:-3].rstrip()
    return text


def read_template_columns(file_bytes: bytes) -> list[str]:
    """Extract column headers from the first non-empty row of a template Excel."""
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes))
    ws = wb.active
    columns: list[str] = []

    for row in ws.iter_rows(min_row=1, max_row=min(ws.max_row, 10), values_only=True):
        non_empty = [str(c).strip() for c in row if c is not None]
        if len(non_empty) >= 2:
            columns = non_empty
            break

    wb.close()
    return columns


def generate_output_excel(rows: list[dict], columns: list[str]) -> io.BytesIO:
    """Generate a styled Excel file from rows and column headers."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Digitized Data"

    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="2563EB", end_color="2563EB", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell_align = Alignment(vertical="top", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    for ci, col_name in enumerate(columns, 1):
        cell = ws.cell(row=1, column=ci, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = thin_border

    for ri, row_data in enumerate(rows, 2):
        for ci, col_name in enumerate(columns, 1):
            value = row_data.get(col_name)
            if value is None or value == "null":
                value = ""
            cell = ws.cell(row=ri, column=ci, value=value)
            cell.alignment = cell_align
            cell.border = thin_border

    for ci, col_name in enumerate(columns, 1):
        max_w = len(col_name)
        for row in ws.iter_rows(min_row=2, min_col=ci, max_col=ci):
            for cell in row:
                if cell.value:
                    max_w = max(max_w, len(str(cell.value)))
        ws.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = min(max_w + 4, 50)

    ws.freeze_panes = "A2"

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Claude extraction
# ---------------------------------------------------------------------------

def build_extraction_prompt() -> str:
    """Build the user prompt for raw extraction (no template mapping)."""
    return """Extract ALL line items from this purchase order / invoice.

**Instructions:**
1. The document may be rotated or sideways — identify the correct reading orientation first.
2. Identify ALL column headers in the document and list them in the "columns" array.
3. For EACH row (anchored by S.No), read EVERY cell LEFT to RIGHT within that row.
   CRITICAL: Stay in the SAME row — do NOT accidentally read a value from an adjacent row.
4. For the Quantity column: extract the EXACT value including unit (e.g., "60 POUCH", "3 TIN", "8.000 KG").
5. After extracting each row, VERIFY: does Qty_number x Rate = Amount? If not, re-read that row.
6. If a value is uncertain, include your best reading and add it to low_confidence_cells.
7. Double-check all numbers for accuracy — pay special attention to quantities and amounts.
8. Preserve codes, part numbers, identifiers exactly as written.

Return ONLY valid JSON (no markdown fences):
{
  "columns": ["Column1", "Column2", ...],
  "rows": [
    {"Column1": "value1", "Column2": "value2", ...},
    ...
  ],
  "document_type": "Purchase Order / Invoice / etc.",
  "total_line_items": 0,
  "summary": "Brief description of what was extracted",
  "low_confidence_cells": [
    {"row": 0, "column": "Column Name", "reason": "Why uncertain"}
  ],
  "warnings": ["Any accuracy or readability concerns"]
}"""


async def extract_from_images(images: list[tuple[str, str]]) -> dict:
    """Extract data from one or more images in a single Claude call.

    ``images`` is a list of (base64_data, media_type) tuples.
    """
    prompt = build_extraction_prompt()

    content: list[dict] = []
    for idx, (b64, mt) in enumerate(images, 1):
        if len(images) > 1:
            content.append({"type": "text", "text": f"--- Page {idx} of {len(images)} ---"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": mt, "data": b64},
        })
    content.append({"type": "text", "text": prompt})

    response = _get_client().messages.create(
        model=MODEL,
        max_tokens=16384,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    text = strip_markdown_fences(response.content[0].text)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Column mapping — deterministic fuzzy matching
# ---------------------------------------------------------------------------

COLUMN_ALIASES: dict[str, list[str]] = {
    "si no": ["s.no", "sno", "sr", "serial", "sl", "si", "s. no", "sr.no", "sr no"],
    "hsn/sac": ["hsn", "sac", "hsn code", "sac code", "hsn/sac"],
    "description of goods": ["item", "product", "goods", "particular", "material",
                              "name", "description of goods", "product name", "item name"],
    "description": ["description", "desc", "details", "specification", "spec"],
    "quantity": ["qty", "quantity", "order qty", "qty ordered", "ordered qty"],
    "rate": ["rate", "price", "unit price", "mrp", "unit rate"],
    "gst rate": ["gst", "gst rate", "gst %", "tax", "tax rate", "igst", "cgst", "sgst", "tax %"],
    "amount": ["amount", "total", "value", "net amount", "total amount", "amt"],
}


def auto_map_columns(detected_columns: list[str], template_columns: list[str]) -> dict[str, Optional[str]]:
    """Map detected columns to template columns using fuzzy matching.

    Returns {detected_col: template_col_or_None}.
    """
    mapping: dict[str, Optional[str]] = {}
    used_template: set[str] = set()

    for det_col in detected_columns:
        det_lower = det_col.lower().strip()
        best_match: Optional[str] = None
        best_score = 0

        for tmpl_col in template_columns:
            if tmpl_col in used_template:
                continue
            tmpl_lower = tmpl_col.lower().strip()

            # Exact match
            if det_lower == tmpl_lower:
                best_match = tmpl_col
                best_score = 100
                break

            # Check if either contains the other
            if det_lower in tmpl_lower or tmpl_lower in det_lower:
                score = 80
                if score > best_score:
                    best_match = tmpl_col
                    best_score = score
                continue

            # Check aliases: find which alias group the detected column belongs to
            for _alias_key, aliases in COLUMN_ALIASES.items():
                det_matches_alias = any(a in det_lower or det_lower in a for a in aliases) or det_lower == _alias_key
                tmpl_matches_alias = any(a in tmpl_lower or tmpl_lower in a for a in aliases) or tmpl_lower == _alias_key

                if det_matches_alias and tmpl_matches_alias:
                    score = 60
                    if score > best_score:
                        best_match = tmpl_col
                        best_score = score
                    break

        mapping[det_col] = best_match
        if best_match:
            used_template.add(best_match)

    return mapping


def apply_mapping(rows: list[dict], mapping: dict[str, Optional[str]], template_columns: list[str]) -> list[dict]:
    """Convert raw rows to template column structure using the mapping."""
    mapped = []
    for row in rows:
        new_row = {}
        for det_col, tmpl_col in mapping.items():
            if tmpl_col:
                new_row[tmpl_col] = row.get(det_col, "")
        # Fill unmapped template columns with empty string
        for tc in template_columns:
            if tc not in new_row:
                new_row[tc] = ""
        mapped.append(new_row)
    return mapped


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff"}


class SetKeyRequest(BaseModel):
    api_key: str


class UpdateDataRequest(BaseModel):
    session_id: str
    rows: list[dict]


class UpdateMappingRequest(BaseModel):
    session_id: str
    mapping: dict[str, Optional[str]]


# ---- API Key ----

@app.get("/api/check-key")
async def check_key():
    return {"has_key": bool(_api_key), "masked": f"...{_api_key[-6:]}" if len(_api_key) > 6 else ""}


@app.post("/api/set-key")
async def set_key(req: SetKeyRequest):
    global _api_key
    key = req.api_key.strip()
    if not key:
        raise HTTPException(400, "API key cannot be empty")
    _api_key = key
    return {"ok": True, "masked": f"...{key[-6:]}"}


# ---- Step 1: Extract ----

@app.post("/api/extract")
async def extract_document(
    images: list[UploadFile] = File(...),
):
    """Accept 1-4 PO images, extract line items using Claude Vision."""
    cleanup_sessions()

    if len(images) > 4:
        raise HTTPException(400, "Maximum 4 images allowed per bill.")
    if len(images) == 0:
        raise HTTPException(400, "At least 1 image is required.")

    # Validate all files are images
    for f in images:
        ext = os.path.splitext(f.filename.lower())[1]
        if ext not in IMAGE_EXTS:
            raise HTTPException(400, f"File '{f.filename}' is not a supported image format. Use JPG, PNG, or WEBP.")

    # Read and encode all images
    encoded_images = []
    filenames = []
    for f in images:
        data = await f.read()
        b64, media_type = encode_image(data, f.content_type or "")
        encoded_images.append((b64, media_type))
        filenames.append(f.filename)

    # Call Claude
    try:
        result = await extract_from_images(encoded_images)
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"AI returned invalid JSON: {e}")
    except anthropic.APIError as e:
        raise HTTPException(500, f"AI API error: {e}")

    # Get columns from extraction result
    detected_columns = result.get("columns", [])
    if not detected_columns and result.get("rows"):
        # Fallback: infer columns from first row keys
        detected_columns = list(result["rows"][0].keys())

    # Validate math
    math_errors = validate_math(result.get("rows", []), detected_columns)

    # Create session
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "created_at": time.time(),
        "detected_columns": detected_columns,
        "raw_data": result,
        "corrected_rows": None,
        "template_columns": None,
        "column_mapping": None,
        "input_filenames": filenames,
    }

    return {
        "session_id": session_id,
        "columns": detected_columns,
        "rows": result.get("rows", []),
        "math_errors": math_errors,
        "summary": result.get("summary", ""),
        "warnings": result.get("warnings", []),
        "low_confidence_cells": result.get("low_confidence_cells", []),
        "document_type": result.get("document_type", ""),
        "total_line_items": result.get("total_line_items", 0),
    }


# ---- Step 2: Review & Update ----

@app.post("/api/update-data")
async def update_data(req: UpdateDataRequest):
    """Save user's corrected rows after review."""
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(404, "Session expired. Please re-upload.")

    session["corrected_rows"] = req.rows

    # Re-validate math on corrected data
    math_errors = validate_math(req.rows, session["detected_columns"])

    return {"ok": True, "math_errors": math_errors}


@app.get("/api/download-csv/{session_id}")
async def download_csv(session_id: str):
    """Download the current data as CSV."""
    session = sessions.get(session_id)
    if not session:
        raise HTTPException(404, "Session expired. Please re-upload.")

    rows = session.get("corrected_rows") or session["raw_data"].get("rows", [])
    columns = session["detected_columns"]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

    csv_bytes = buf.getvalue().encode("utf-8")
    csv_buf = io.BytesIO(csv_bytes)

    first_name = session["input_filenames"][0] if session["input_filenames"] else "document"
    filename = f"{os.path.splitext(first_name)[0]}_extracted.csv"

    return StreamingResponse(
        csv_buf,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---- Step 3: Template Mapping & Download ----

@app.post("/api/convert")
async def convert_to_template(
    template_file: UploadFile = File(...),
    session_id: str = Form(...),
):
    """Upload template Excel + session_id, auto-map columns."""
    session = sessions.get(session_id)
    if not session:
        raise HTTPException(404, "Session expired. Please re-upload.")

    if not template_file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(400, "Template must be an Excel file (.xlsx)")

    template_bytes = await template_file.read()

    try:
        template_columns = read_template_columns(template_bytes)
    except Exception as e:
        raise HTTPException(400, f"Failed to read template: {e}")

    if not template_columns:
        raise HTTPException(400, "No column headers found in template (checked first 10 rows)")

    # Auto-map columns
    detected_columns = session["detected_columns"]
    mapping = auto_map_columns(detected_columns, template_columns)

    # Store in session
    session["template_columns"] = template_columns
    session["column_mapping"] = mapping

    # Build preview with mapping applied
    rows = session.get("corrected_rows") or session["raw_data"].get("rows", [])
    mapped_rows = apply_mapping(rows, mapping, template_columns)

    # Find unmapped columns
    unmapped_detected = [c for c, t in mapping.items() if t is None]
    unmapped_template = [t for t in template_columns if t not in mapping.values()]

    return {
        "session_id": session_id,
        "template_columns": template_columns,
        "detected_columns": detected_columns,
        "mapping": mapping,
        "unmapped_detected": unmapped_detected,
        "unmapped_template": unmapped_template,
        "preview_rows": mapped_rows,
    }


@app.post("/api/update-mapping")
async def update_mapping(req: UpdateMappingRequest):
    """User adjusts column mapping manually."""
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(404, "Session expired. Please re-upload.")

    session["column_mapping"] = req.mapping

    # Rebuild preview
    rows = session.get("corrected_rows") or session["raw_data"].get("rows", [])
    template_columns = session["template_columns"]
    mapped_rows = apply_mapping(rows, req.mapping, template_columns)

    return {
        "preview_rows": mapped_rows,
        "template_columns": template_columns,
    }


@app.get("/api/download-excel/{session_id}")
async def download_excel(session_id: str):
    """Download final Excel in template format."""
    session = sessions.get(session_id)
    if not session:
        raise HTTPException(404, "Session expired. Please re-upload.")

    if not session.get("template_columns") or not session.get("column_mapping"):
        raise HTTPException(400, "Template mapping not configured yet. Please complete Step 3.")

    rows = session.get("corrected_rows") or session["raw_data"].get("rows", [])
    mapping = session["column_mapping"]
    template_columns = session["template_columns"]

    mapped_rows = apply_mapping(rows, mapping, template_columns)
    buf = generate_output_excel(mapped_rows, template_columns)

    first_name = session["input_filenames"][0] if session["input_filenames"] else "document"
    filename = f"{os.path.splitext(first_name)[0]}_final.xlsx"

    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
