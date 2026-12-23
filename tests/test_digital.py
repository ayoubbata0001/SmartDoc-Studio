"""Native digital PDF and OCR integration tests."""
import json
from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfReader
from fastapi.testclient import TestClient
from src.digital import DigitalDraft, TextLine, render_pdf, installed_languages
from src.web_api import app

client = TestClient(app)


def verify_native(pdf, expected):
    page = PdfReader(BytesIO(pdf)).pages[0]
    assert expected in page.extract_text()
    objects = page["/Resources"].get("/XObject", {})
    if hasattr(objects, "get_object"):
        objects = objects.get_object()
    assert all(ref.get_object().get("/Subtype") != "/Image" for ref in objects.values())
    assert b"Tj" in page.get_contents().get_data()
    assert "/Font" in page["/Resources"]


def test_true_digital_pdf():
    draft = DigitalDraft(width=800, height=1100, lines=[
        TextLine(id="line", text="Document numerique", x=80, y=100, w=350,
                 h=28, baseline=128, size=32, confidence=99, family="serif",
                 bold=True, color="#006699")
    ])
    verify_native(render_pdf(draft), "Document numerique")


def test_digital_workflow():
    if "eng" not in installed_languages():
        pytest.skip("Tesseract English not available")
    demo = Path("frontend/public/demo-document.png").read_bytes()
    files = {"file": ("demo.png", demo, "image/png")}
    scan = client.post("/api/scan", files=files, data={"method": "auto", "rotation": "0"})
    assert scan.status_code == 200
    r = client.post("/api/digital", files=files, data={
        "corners": json.dumps(scan.json()["corners"]), "rotation": "0", "language": "eng"})
    assert r.status_code == 200, r.text
    draft = r.json()
    assert len(draft["lines"]) > 0
    draft["lines"][0]["text"] = "Texte verifie"
    draft["lines"][0]["edited"] = True
    pdf = client.post("/api/digital/pdf", json=draft)
    assert pdf.status_code == 200
    verify_native(pdf.content, "Texte verifie")
