import base64
import io
import os
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from file_reader import BUDGET, LIMIT, InputError, extract, read_upload


def package(entries):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, text in entries.items():
            z.writestr(path, text)
    return out.getvalue()


def word_file():
    return package(
        {
            "word/document.xml": """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body><w:p><w:r><w:t>Invoice</w:t></w:r></w:p><w:tbl><w:tr>
<w:tc><w:p><w:r><w:t>Total</w:t></w:r></w:p></w:tc>
<w:tc><w:p><w:r><w:t>420 USD</w:t></w:r></w:p></w:tc>
</w:tr></w:tbl></w:body></w:document>"""
        }
    )


def workbook():
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    parts = {
        "xl/workbook.xml": f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="West" sheetId="1" r:id="rId1"/><sheet name="East" sheetId="2" r:id="rId2"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in (1, 2)
        )
        + "</Relationships>",
    }
    for n in (1, 2):
        parts[f"xl/worksheets/sheet{n}.xml"] = (
            f'<worksheet xmlns="{ns}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Total</t></is></c><c r="B1"><v>{210 * n}</v></c></row></sheetData></worksheet>'
        )
    parts["_rels/.rels"] = f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>'
    parts["[Content_Types].xml"] = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>'
    return package(parts)


def pdf_file():
    stream = "BT /F1 20 Tf 65 700 Td (Invoice total 420 USD) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    pdf = "%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n{obj}\nendobj\n"
    start = len(pdf)
    pdf += "xref\n0 6\n0000000000 65535 f \n" + "".join(
        f"{n:010d} 00000 n \n" for n in offsets
    )
    return (
        pdf + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    ).encode()


def upload(name, raw):
    return read_upload({"name": name, "content": base64.b64encode(raw).decode()})


class FileTests(unittest.TestCase):
    def test_bounds_and_formats(self):
        for data in [b"", b"x" * (LIMIT + 1)]:
            with self.assertRaises(InputError):
                extract(".csv", data)
        with patch("subprocess.run") as run, self.assertRaises(InputError):
            upload("bad.exe", b"data")
        run.assert_not_called()
        result = extract(".csv", b"Name,amount\n" + b"a" * (BUDGET + 1))
        self.assertEqual(len(result["parts"][0]["text"]), BUDGET)
        self.assertTrue(result["warnings"])

    @unittest.skipUnless(
        os.getenv("DF_READER_PYTHON"),
        "Set DF_READER_PYTHON to test the perception environment",
    )
    def test_live_formats(self):
        self.assertTrue(Path(os.environ["DF_READER_PYTHON"]).is_file())
        for name, data in [
            ("bill.pdf", pdf_file()),
            ("bill.docx", word_file()),
            ("bill.csv", b"Total,420"),
        ]:
            with self.subTest(name=name):
                self.assertIn("420", upload(name, data)["parts"][0]["text"])
        sheets = upload("book.xlsx", workbook())["parts"]
        self.assertEqual([s["title"] for s in sheets], ["West", "East"])
        self.assertIn("420", sheets[1]["text"])
        for name in ["a.docx", "bad.pdf", "broken.xlsx"]:
            with self.assertRaises(InputError):
                upload(name, b"bogus")
