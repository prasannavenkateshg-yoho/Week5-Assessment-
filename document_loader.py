"""
Task 1 — Unified Multi-Format Document Loader:
- load_document(path) returns list of {text, source, page_or_section} for:
  * PDF (digital text via PyMuPDF + automatic OCR fallback via pytesseract for scanned pages)
  * DOCX (paragraphs grouped by heading/section via python-docx)
  * XLSX (every sheet converted row-by-row via openpyxl)
"""

import io
from pathlib import Path
from docx import Document
import openpyxl
from PIL import Image
import pymupdf as fitz

try:
    import pytesseract
    HAS_PYTESSERACT = True
except ImportError:
    HAS_PYTESSERACT = False


def _ocr_pdf_page(page) -> str:
    """Renders a scanned PDF page to 250 DPI PNG via PyMuPDF and runs Tesseract OCR."""
    if not HAS_PYTESSERACT:
        return "[OCR fallback unavailable: install pytesseract and Tesseract-OCR]"
    try:
        pix = page.get_pixmap(dpi=250)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang="eng").strip()
        return text or "[OCR returned empty text]"
    except Exception as exc:
        return f"[OCR fallback error: {exc}]"


def load_document(path: str | Path) -> list[dict]:
    """
    Unified loader returning [{text, source, page_or_section}, ...] for PDF, DOCX, and XLSX.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Document not found: {p}")

    ext = p.suffix.lower()
    items: list[dict] = []

    if ext == ".pdf":
        doc = fitz.open(p)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if len(text) < 25:
                # Scanned page detected -> run OCR fallback
                text = _ocr_pdf_page(page)
                label = f"Page {page_num} (OCR)"
            else:
                label = f"Page {page_num}"
            if text:
                items.append({"text": text, "source": p.name, "page_or_section": label})
        doc.close()

    elif ext == ".docx":
        doc = Document(p)
        current_section = "Introduction"
        buffer: list[str] = []
        for para in doc.paragraphs:
            t = para.text.strip()
            if not t:
                continue
            if para.style and para.style.name.startswith("Heading"):
                if buffer:
                    items.append({
                        "text": "\n".join(buffer),
                        "source": p.name,
                        "page_or_section": current_section,
                    })
                    buffer = []
                current_section = t
            else:
                buffer.append(t)
        if buffer:
            items.append({
                "text": "\n".join(buffer),
                "source": p.name,
                "page_or_section": current_section,
            })

    elif ext in {".xlsx", ".xls"}:
        wb = openpyxl.load_workbook(p, data_only=True)
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
            for r_idx, row in enumerate(rows[1:], start=2):
                if all(v is None for v in row):
                    continue
                kv = ", ".join(f"{h}={'' if v is None else v}" for h, v in zip(headers, row))
                items.append({
                    "text": f"Sheet {sheet_name} record: {kv}",
                    "source": p.name,
                    "page_or_section": f"Sheet:{sheet_name} Row {r_idx}",
                })
        wb.close()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return items
