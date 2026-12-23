"""Tests d'intégration à lancer à la racine du projet SmartDoc."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from src.web_api import app

client = TestClient(app)
DEMO = Path("frontend/public/demo-document.png")


def test_health():
    assert client.get("/api/health").json()["status"] == "online"


def test_scan_and_exports():
    content = DEMO.read_bytes()
    response = client.post("/api/scan", files={"file": ("demo.png", content, "image/png")},
                           data={"method": "auto", "rotation": "0"})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "success"
    assert len(result["corners"]) == 4
    assert len(result["debug"]) == 6
    png = base64.b64decode(result["corrected_image"].split(",")[1])
    pdf = client.post("/api/pdf", files={"file": ("scan.png", png, "image/png")})
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    manual = client.post("/api/manual", files={"file": ("demo.png", content, "image/png")},
                         data={"corners": json.dumps(result["corners"]), "rotation": "-90"})
    assert manual.status_code == 200
    assert manual.json()["method"] == "manual"


def test_bad_input():
    invalid = client.post("/api/scan", files={"file": ("bad.png", b"bad", "image/png")})
    assert invalid.status_code == 400


def test_empty_document():
    blank = cv2.imencode(".png", np.zeros((400, 400, 3), np.uint8))[1].tobytes()
    response = client.post("/api/scan", files={"file": ("blank.png", blank, "image/png")})
    assert response.status_code == 200 and response.json()["status"] == "not_detected"


def test_metrics():
    response = client.get("/api/metrics")
    assert response.status_code == 200
    assert "versions" in response.json()
