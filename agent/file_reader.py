"""Bounded local document extraction. Run in the separate perception environment."""

import contextlib
import csv
import io
import json
import os
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

LIMIT = 8 * 1024**2
BUDGET = 250000
PICTURES = {".jpg", ".jpeg", ".png", ".webp"}
BOOKS = {".xls", ".xlsx", ".xlsb", ".xlsm", ".ods"}
FORMATS = PICTURES | BOOKS | {".pdf", ".docx"}
TEXT = {
    ".txt",
    ".csv",
    ".tsv",
    ".md",
    ".log",
    ".json",
    ".xml",
    ".html",
    ".css",
    ".py",
    ".js",
    ".ts",
    ".cs",
    ".cpp",
    ".java",
    ".go",
    ".rs",
    ".yml",
    ".yaml",
    ".sql",
}


class InputError(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise InputError(message)


def archive(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = z.infolist()
        check(
            len(files) <= 3000 and sum(i.file_size for i in files) <= 48 * 1024**2,
            "Expanded document is too large. Export a smaller selection.",
        )
        check(
            not any(i.flag_bits & 1 for i in files),
            "Unlock the document before uploading.",
        )
        if "word/document.xml" in z.namelist():
            return z.read("word/document.xml")


def word(data):
    from defusedxml.ElementTree import fromstring

    xml = archive(data)
    check(xml, "Missing Word document body.")
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    body = fromstring(xml).find(ns + "body")
    check(body is not None, "Unsupported Word format. Save as DOCX.")

    def paragraph(p):
        return "".join(
            (t.text or "")
            if t.tag == ns + "t"
            else "\t"
            if t.tag == ns + "tab"
            else "\n"
            for t in p.iter()
            if t.tag in (ns + "t", ns + "tab", ns + "br")
        )

    rows = []
    for block in body:
        if block.tag == ns + "p":
            rows.append(paragraph(block))
        elif block.tag == ns + "tbl":
            for tr in block.findall(ns + "tr"):
                rows.append(
                    "\t".join(
                        " ".join(paragraph(p) for p in cell.iter(ns + "p"))
                        for cell in tr.findall(ns + "tc")
                    )
                )
    yield "Word document", "\n".join(rows)


def spreadsheet(data):
    from python_calamine import CalamineWorkbook

    if data.startswith(b"PK"):
        archive(data)
    with CalamineWorkbook.from_filelike(io.BytesIO(data)) as wb:
        check(len(wb.sheet_names) <= 100, "Use a workbook with up to 100 sheets.")
        for name in wb.sheet_names:
            sheet = wb.get_sheet_by_name(name)
            if not sheet.height or not sheet.width:
                continue
            check(
                sheet.height * sheet.width <= 500000,
                "Sheet is too large. Export a smaller range as CSV.",
            )
            out = io.StringIO()
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            for row in sheet.iter_rows():
                writer.writerow(row)
                if out.tell() > BUDGET:
                    break
            yield name, out.getvalue()


@lru_cache(maxsize=1)
def ocr():
    import torch
    from perception.ocr import OCR

    torch.set_num_threads(4)
    return OCR(lang="en", use_cuda=False)


@lru_cache(maxsize=1)
def tagger():
    from perception.tags import Tagger, load_tags

    return Tagger("google/siglip2-base-patch16-224", "cpu", load_tags(None))


def picture(data, warnings):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as raw:
        check(
            raw.width * raw.height <= 16000000
            and not getattr(raw, "is_animated", False),
            "Use a still image up to 16 megapixels.",
        )
        im = ImageOps.exif_transpose(raw).convert("RGB")
    im.thumbnail((2048, 2048))
    parts = []
    try:
        text = ocr().read(im)["text"].strip()
        if text:
            parts.append(text)
    except (ImportError, RuntimeError, ValueError, OSError):
        warnings.append("Text recognition unavailable. Check the local OCR models.")
    try:
        labels = tagger().tag([im], top_k=5)[0]
        if labels:
            parts.append(
                "Possible image labels: " + ", ".join(x["label"] for x in labels)
            )
    except (ImportError, RuntimeError, ValueError, OSError):
        warnings.append("Image labels unavailable. Check the local SigLIP 2 cache.")
    yield "Image analysis", "\n\n".join(parts)


def pdf(data, warnings):
    import pypdfium2 as pdfium

    scanned = 0
    doc = pdfium.PdfDocument(data)
    try:
        check(len(doc) <= 200, "Use a PDF with up to 200 pages.")
        for i in range(len(doc)):
            page = doc[i]
            try:
                text = page.get_textpage().get_text_bounded().strip()
                label = f"Page {i + 1}"
                if not text:
                    if scanned >= 8:
                        if scanned == 8:
                            warnings.append(
                                "Only the first 8 scanned pages were processed. Split the PDF for more."
                            )
                        scanned += 1
                        continue
                    scanned += 1
                    longest = max(page.get_size())
                    check(longest > 0, "Invalid PDF page size.")
                    bitmap = page.render(scale=min(3, 2000 / longest))
                    text = ocr().read(bitmap.to_pil().convert("RGB"))["text"]
                    label += " · OCR"
                if not text.strip():
                    warnings.append(f"No text detected on page {i + 1}.")
                yield label, text
            finally:
                page.close()
    finally:
        doc.close()


def extract(ext, data):
    check(0 < len(data) <= LIMIT, "Use a nonempty file up to 8 MiB.")
    warnings = []
    if ext == ".pdf":
        rows = pdf(data, warnings)
    elif ext in BOOKS:
        rows = spreadsheet(data)
    elif ext == ".docx":
        rows = word(data)
    elif ext in PICTURES:
        rows = picture(data, warnings)
    elif ext in TEXT:
        rows = [("Text", data.decode("utf-8-sig"))]
    else:
        raise InputError("Use a PDF, DOCX, Excel, CSV, text file or still image.")
    parts = []
    remaining = BUDGET
    for title, text in rows:
        text = (
            text.replace("\r\n", "\n")
            .replace("\0", "")
            .replace("<|", "< |")
            .replace("|>", "| >")
            .strip()
        )
        if text and remaining:
            parts.append({"title": title, "text": text[:remaining]})
        if len(text) > remaining:
            warnings.append(
                "Preview limited to 250,000 characters. Split the file to include later content."
            )
            break
        remaining -= len(text)
    check(parts, "No text or image labels found. Check the file or use a clearer scan.")
    return {"parts": parts, "warnings": warnings}


def tile_offsets(size):
    """Overlapping views keep small lettering at the original scale."""
    import math

    count = max(1, math.ceil((size - 128) / (960 - 128)))
    return (
        [round((size - 960) * i / (count - 1)) for i in range(count)]
        if count > 1
        else [0]
    )


def same_line(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    common = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return common > 0.65 * min((x1 - x0) * (y1 - y0), (u1 - u0) * (v1 - v0))


def control_boxes(image, lines):
    """Locate possible UI controls. Geometric hints are not verified object labels."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 38, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours[:12000]:
        x, y, width, height = cv2.boundingRect(contour)
        if not (12 <= height <= 86 and 12 <= width <= w * 0.6):
            continue
        if cv2.contourArea(contour) < 0.84 * width * height:
            continue
        outline = cv2.approxPolyDP(contour, 0.08 * height, True)
        if len(outline) != 4 or not cv2.isContourConvex(outline):
            continue
        box = [
            round(100 * v / b, 2)
            for v, b in zip((x, y, x + width, y + height), (w, h, w, h), strict=True)
        ]
        if any(same_line(box, entry["box"]) for entry in found):
            continue
        labels = [line for line in lines if same_line(box, line["box"])]
        if height <= 48 and 0.87 <= width / height <= 1.15 and not labels:
            inner = gray[
                y + height // 4 : y + 3 * height // 4,
                x + width // 4 : x + 3 * width // 4,
            ]
            if inner.size == 0:
                continue
            if inner.std() < 9:
                kind = "Empty square"
            elif inner.std() > 32:
                kind = "Marked square"
            else:
                continue
        elif width >= height * 1.6 and height >= 21 and len(labels) == 1:
            kind = "Labeled rectangle"
        else:
            continue
        found.append({"box": box, "kind": kind})
        if len(found) >= 32:
            break
    return sorted(found, key=lambda item: (item["box"][1], item["box"][0]))


def layout(data):
    """Input is the normalized Core PNG. Return bounded, labeled text boxes."""
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=("PNG",)) as raw:
        check(max(raw.size) <= 2304, "Image too large for detailed reading.")
        picture = raw.convert("RGB")
    width, height = picture.size
    detections = []
    for x in tile_offsets(width):
        for y in tile_offsets(height):
            right, bottom = min(width, x + 960), min(height, y + 960)
            tile = picture.crop((x, y, right, bottom))
            for line in ocr().read(tile)["lines"][:256]:
                xs, ys = zip(*line["box"], strict=True)
                left = max(x, x + min(xs))
                top = max(y, y + min(ys))
                end = min(right, x + max(xs))
                base = min(bottom, y + max(ys))
                if left >= end or top >= base:
                    continue
                edge = (
                    x > 0
                    and left < x + 5
                    or y > 0
                    and top < y + 5
                    or right < width
                    and end > right - 5
                    or bottom < height
                    and base > bottom - 5
                )
                text = (
                    " ".join(line["text"].split())
                    .replace("<|", "< |")
                    .replace("|>", "| >")[:180]
                )
                if not text or "\0" in text:
                    continue
                score = round(line["confidence"] * 100)
                box = [
                    round(val * 100 / scale, 2)
                    for val, scale in zip(
                        (left, top, end, base),
                        (width, height, width, height),
                        strict=True,
                    )
                ]
                detections.append((edge, -score, box, text))
    lines = []
    for _, neg, box, text in sorted(detections):
        if any(same_line(box, other["box"]) for other in lines):
            continue
        lines.append({"box": box, "confidence": -neg, "text": text})
        if len(lines) == 160:
            break
    lines.sort(key=lambda item: (round(item["box"][1] / 1.5), item["box"][0]))
    return {
        "lines": lines,
        "limited": len(lines) == 160,
        "controls": control_boxes(picture, lines),
    }


def read_layout(blob):
    return run_reader(blob, "layout")


def read_upload(data):
    import base64

    name = data.get("name")
    encoded = data.get("content")
    check(
        isinstance(name, str) and 0 < len(name) <= 160 and isinstance(encoded, str),
        "Choose a valid file.",
    )
    ext = Path(name).suffix.lower()
    check(ext in FORMATS | TEXT, "Unsupported file. Save older Word files as DOCX.")
    blob = base64.b64decode(encoded, validate=True)
    check(0 < len(blob) <= LIMIT, "Use a nonempty file up to 8 MiB.")
    return run_reader(blob, ext)


def run_reader(blob, ext):
    import subprocess

    python = (
        Path(__file__).resolve().parents[1]
        / "perception-service"
        / ".venv"
        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    python = Path(os.getenv("DF_READER_PYTHON", python))
    check(
        python.is_file(),
        "Install the perception-service environment for local file reading.",
    )
    try:
        result = subprocess.run(
            [str(python), "-I", str(Path(__file__).resolve()), ext],
            input=blob,
            capture_output=True,
            timeout=110,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise InputError(
            "File processing timed out. Try fewer pages or a smaller image."
        ) from None
    check(
        result.returncode == 0 and result.stdout,
        "The local file reader stopped. Try a smaller document.",
    )
    response = json.loads(result.stdout)
    check("error" not in response, response.get("error"))
    return response


if __name__ == "__main__":
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
    )
    with contextlib.redirect_stdout(sys.stderr):
        try:
            if sys.argv[1] == "layout":
                response = layout(sys.stdin.buffer.read(17 * 1024**2))
            else:
                response = extract(sys.argv[1], sys.stdin.buffer.read(LIMIT + 1))
        except InputError as exc:
            response = {"error": str(exc)}
        except ImportError:
            response = {
                "error": "Install the document reader dependencies in the perception environment."
            }
        except Exception:  # noqa: BLE001 - do not expose filenames or parser internals
            response = {
                "error": "Cannot read this file. Check its format, remove password protection or export it again."
            }
    print(json.dumps(response))
