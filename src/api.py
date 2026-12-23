
import base64

import cv2
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .pipeline import process_image


app = FastAPI(
    title="SmartDoc API",
    description="Document Perspective Correction Engine",
    version="1.0.0"
)


def encode_image(image):

    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise HTTPException(500, "Encodage impossible")

    return "data:image/png;base64," + base64.b64encode(
        buffer.tobytes()
    ).decode("utf-8")


@app.get("/api/health")
def health():

    return {
        "status": "online",
        "engine": "SmartDoc",
        "opencv_version": cv2.__version__
    }


@app.post("/api/scan")
def scan_document(
    file: UploadFile = File(...),
    method: str = Form("auto"),
    rotation: int = Form(0)
):

    allowed_methods = [
        "auto", "standard", "sensitive", "lab", "clahe"
    ]

    if method not in allowed_methods:
        raise HTTPException(400, "Méthode invalide")

    if rotation not in [0, 90, -90, 180]:
        raise HTTPException(400, "Rotation invalide")

    max_bytes = 20 * 1024 * 1024

    content = file.file.read(max_bytes + 1)

    if len(content) > max_bytes:
        raise HTTPException(413, "Image trop volumineuse")

    if not content:
        raise HTTPException(400, "Fichier vide")

    array = np.frombuffer(content, dtype=np.uint8)

    try:
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    except cv2.error:
        raise HTTPException(400, "Image invalide")

    if image is None:
        raise HTTPException(400, "Image invalide")

    if image.shape[0] * image.shape[1] > 25_000_000:
        raise HTTPException(413, "Résolution excessive")

    result = process_image(
        image,
        rotation=rotation,
        method=method
    )

    if result["status"] != "success":

        raise HTTPException(
            status_code=422,
            detail="Document non détecté"
        )

    return {
        "status": "success",
        "corrected_image": encode_image(result["image"]),
        "method": result["method"],
        "attempted_methods": result["attempted_methods"],
        "processing_time_ms": result["processing_time_ms"],
        "corners": result["corners"].tolist(),
        "homography": result["homography"].tolist(),
        "lines_count": result["lines_count"],
        "rotation": result["rotation"]
    }
