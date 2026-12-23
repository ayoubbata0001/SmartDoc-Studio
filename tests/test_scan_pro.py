import cv2
import numpy as np
from src.scan_pro import find_document, warp_document, clean_document, auto_rotate, make_pdf, pdf_page


def test_geometry_and_cleaning():
    # Trapezoidal page on dark background.
    scene = np.full((700, 900, 3), 36, dtype=np.uint8)
    points = np.float32([[220, 90], [665, 130], [720, 580], [170, 625]])
    cv2.fillConvexPoly(scene, points.astype(np.int32), (220, 220, 220))
    for y in range(200, 520, 32):
        cv2.line(scene, (260, y), (610, y), (25, 25, 25), 3)
    found, score = find_document(scene)
    assert found is not None and score > 0
    assert np.max(np.linalg.norm(found-points, axis=1)) < 15
    corrected, matrix = warp_document(scene, found)
    assert matrix.shape == (3, 3)
    cleaned = clean_document(corrected, "bw")
    assert cleaned.ndim == 2 and set(np.unique(cleaned)) <= {0, 255}
    assert (cleaned == 255).mean() > .75
    assert clean_document(corrected, "original").shape == corrected.shape
    assert sorted(pdf_page(cleaned).size) == [2480, 3508]
    assert make_pdf(cleaned).startswith(b"%PDF")


def test_blank_and_no_ocr(monkeypatch):
    blank = np.full((300, 500, 3), 120, dtype=np.uint8)
    assert find_document(blank)[0] is None
    monkeypatch.setattr("src.scan_pro.ocr_available", lambda: False)
    assert auto_rotate(blank) == (0, "manual_required")
