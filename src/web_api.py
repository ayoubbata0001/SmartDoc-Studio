"""API locale pour SmartDoc Studio. Réutilise les modules du projet existant."""
from pathlib import Path
from io import BytesIO
import base64
import csv
import json
import subprocess
from time import perf_counter
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from .pipeline import process_image
from .enhancement import generate_edges
from .detection import detect_lines
from .scan_pro import FINISHES, find_document, ordered, warp_document, auto_rotate, rotate as rotate_output, clean_document, make_pdf, ocr_available

from .digital import DigitalDraft, render_pdf, installed_languages
from .digital_sources import local_recognize, vision_recognize
from .vision_ocr import configured, model_name
from .local_vision import status as local_vision_status, model_name as local_model_name

app = FastAPI(title="SmartDoc Studio", version="1.9.0")
ROOT = Path(__file__).resolve().parent.parent
METHODS = {"auto", "standard", "sensitive", "lab", "clahe"}
ROTATIONS = {"auto", "0", "90", "-90", "180"}


def decode(file):
    content = file.file.read(20 * 1024 * 1024 + 1)
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "Fichier limité à 20 Mo.")
    if not content:
        raise HTTPException(400, "Fichier vide.")
    try:
        with Image.open(BytesIO(content)) as header:
            if header.width * header.height > 25_000_000:
                raise HTTPException(413, "Résolution limitée à 25 mégapixels.")
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Format d'image non reconnu.")
    if image is None:
        raise HTTPException(400, "Image impossible à décoder.")
    if min(image.shape[:2]) < 16:
        raise HTTPException(400, "Image trop petite.")
    return image


def encode(image, preview=False):
    if preview and max(image.shape[:2]) > 1200:
        h, w = image.shape[:2]
        s = 1200 / max(h, w)
        image = cv2.resize(image, (max(1, round(w*s)), max(1, round(h*s))), interpolation=cv2.INTER_AREA)
    if preview and image.ndim == 3:
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise HTTPException(500, "Encodage impossible.")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def diagnostic(image, method, corners):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = generate_edges(image, "sensitive" if method in ("pro", "manual") else method)
    lines = detect_lines(edges)
    hough = image.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(hough, (int(x1), int(y1)), (int(x2), int(y2)), (0, 185, 255), 3)
    outline = image.copy()
    if corners is not None:
        poly = np.rint(corners).astype(np.int32)
        cv2.polylines(outline, [poly], True, (0, 220, 100), 4)
        for x, y in poly:
            cv2.circle(outline, (int(x), int(y)), 7, (0, 220, 100), -1)
    return {"original": encode(image, True), "gray": encode(gray, True),
            "blurred": encode(blurred, True), "edges": encode(edges, True),
            "hough": encode(hough, True), "corners": encode(outline, True)}


@app.get("/api/health")
def health():
    ready, local_message = local_vision_status()
    return {"local_vision_available": ready, "local_vision_model": local_model_name(), "local_vision_status": local_message, "status": "online", "engine": "SmartDoc", "opencv_version": cv2.__version__, "ocr_available": ocr_available(), "digital_languages": installed_languages(), "vision_available": configured(), "vision_model": model_name()}


def validate_options(rotation, finish):
    if rotation not in ROTATIONS or finish not in FINISHES:
        raise HTTPException(400, "Rotation ou rendu invalide.")


def complete(image, corrected, matrix, corners, method, attempted, rotation, finish, start):
    angle, orientation_status = auto_rotate(corrected) if rotation == "auto" else (int(rotation), "manual")
    corrected = clean_document(rotate_output(corrected, angle), finish)
    elapsed = (perf_counter()-start)*1000
    h,w=image.shape[:2]
    reference = "sensitive" if method in ("pro", "manual") else method
    lines=detect_lines(generate_edges(image, reference))
    return {"status":"success", "width":w, "height":h,
            "corrected_width":corrected.shape[1], "corrected_height":corrected.shape[0],
            "corrected_image":encode(corrected), "method":method, "attempted_methods":attempted,
            "processing_time_ms":round(elapsed,2), "corners":np.asarray(corners).tolist(),
            "homography":np.asarray(matrix).tolist(), "lines_count":0 if lines is None else len(lines),
            "rotation":angle, "orientation_status":orientation_status, "finish":finish,
            "debug":diagnostic(image, reference, corners)}


@app.post("/api/scan")
def scan(file: UploadFile = File(...), method: str = Form("auto"),
         rotation: str = Form("auto"), finish: str = Form("bw")):
    validate_options(rotation,finish)
    if method not in METHODS:
        raise HTTPException(400, "Méthode invalide.")
    image=decode(file)
    h,w=image.shape[:2]
    start=perf_counter()
    try:
        if method=="auto":
            corners,_=find_document(image)
            attempted=["pro"]
            selected="pro"
            if corners is not None:
                corrected,matrix=warp_document(image,corners)
        else:
            result=process_image(image,rotation=0,method=method)
            attempted=result.get("attempted_methods",[]) or [method]
            selected=result.get("method") or method
            corners=None
            if result["status"]=="success":
                corners=np.float32(result["corners"])
                corrected,matrix=result["image"],result["homography"]
        if corners is None:
            return {"status":"not_detected", "message":"Aucun contour fiable. Ajustez les coins manuellement.",
                    "width":w,"height":h,"method":selected,"attempted_methods":attempted,
                    "debug":diagnostic(image,selected,None)}
        return complete(image,corrected,matrix,corners,selected,attempted,rotation,finish,start)
    except (ValueError,cv2.error) as exc:
        raise HTTPException(422,f"Correction impossible : {exc}")


@app.post("/api/manual")
def manual(file: UploadFile = File(...), corners: str = Form(...),
           rotation: str = Form("auto"), finish: str = Form("bw")):
    validate_options(rotation,finish)
    image=decode(file)
    h,w=image.shape[:2]
    try:
        points=np.array(json.loads(corners),dtype=np.float32)
        if points.shape!=(4,2) or not np.isfinite(points).all():
            raise ValueError("Quatre coins distincts sont requis.")
        if (points<0).any() or (points[:,0]>=w).any() or (points[:,1]>=h).any():
            raise ValueError("Coins hors image.")
        points=ordered(points)
        if not cv2.isContourConvex(points) or cv2.contourArea(points)<w*h*.005:
            raise ValueError("Quadrilatère invalide ou trop petit.")
        start=perf_counter()
        corrected,matrix=warp_document(image,points)
        return complete(image,corrected,matrix,points,"manual",["manual"],rotation,finish,start)
    except (ValueError,TypeError,cv2.error) as exc:
        raise HTTPException(422,str(exc))


@app.post("/api/pdf")
def export_pdf(file: UploadFile = File(...), paper: str = Form("a4"),
               searchable: bool = Form(False)):
    if paper not in ("a4","original"):
        raise HTTPException(400,"Format de page invalide.")
    image=decode(file)
    try:
        output=make_pdf(image,paper,searchable)
    except RuntimeError as exc:
        raise HTTPException(422,str(exc))
    except (OSError,subprocess.SubprocessError) as exc:
        raise HTTPException(422,"Export OCR impossible. Vérifiez Tesseract et ses langues, ou désactivez le texte OCR.") from exc
    return Response(content=output,media_type="application/pdf")


@app.post("/api/digital")
def digital_recognize(file: UploadFile = File(...), corners: str = Form(""),
                      rotation: int = Form(0), language: str = Form("auto"),
                      segmentation: str = Form("auto"), engine: str = Form("tesseract"),
                      source: str = Form("auto"), consent: bool = Form(False)):
    image=decode(file)
    h,w=image.shape[:2]
    try:
        if rotation not in (0,90,-90,180): raise ValueError("Rotation invalide.")
        if engine not in ("tesseract","vision","local_vision") or source not in ("auto","original","rectified"):
            raise ValueError("Moteur ou source invalide.")
        p=None
        if corners and source!="original":
            p=np.array(json.loads(corners),dtype=np.float32)
            if p.shape!=(4,2) or not np.isfinite(p).all():
                raise ValueError("Quatre coins requis.")
            if (p<0).any() or (p[:,0]>=w).any() or (p[:,1]>=h).any():
                raise ValueError("Coins en dehors de l'image.")
            p=ordered(p)
            if not cv2.isContourConvex(p) or cv2.contourArea(p)<w*h*.005:
                raise ValueError("Quadrilatère invalide.")
        if source=="rectified" and p is None:
            raise ValueError("Corrigez d’abord la perspective ou choisissez l’image complète.")
        if engine=="vision":
            if not consent: raise HTTPException(400,"Confirmez l’envoi de l’image au fournisseur IA.")
            return vision_recognize(image,p,rotation,language,source)
        if engine=="local_vision":
            return vision_recognize(image,p,rotation,language,source,engine="local_vision",segmentation=segmentation)
        return local_recognize(image,p,rotation,language,segmentation,source)
    except HTTPException: raise
    except (ValueError,TypeError,cv2.error,RuntimeError) as exc:
        raise HTTPException(422,str(exc)) from exc
    except (OSError,subprocess.SubprocessError) as exc:
        raise HTTPException(422,"OCR impossible ou délai dépassé. Vérifiez Tesseract et les modèles de langues.") from exc


@app.post("/api/digital/pdf")
def digital_pdf(draft: DigitalDraft):
    try:
        return Response(content=render_pdf(draft),media_type="application/pdf")
    except (ValueError,OSError,RuntimeError) as exc:
        raise HTTPException(422,"Impossible de composer le PDF numérique. Vérifiez les polices et les données OCR.") from exc


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(path, label):
    values = rows(path)
    if not values:
        return None
    def boolean(value):
        return str(value).lower() in ("true", "1")
    errors = [float(r["corner_error"]) for r in values if r.get("corner_error")]
    def group(items):
        return {"count": len(items), "iou": sum(float(r["iou"]) for r in items)/len(items),
                "detected": sum(boolean(r["detected"]) for r in items)/len(items),
                "success": sum(boolean(r["success"]) for r in items)/len(items),
                "time_ms": sum(float(r["processing_time_ms"]) for r in items)/len(items)}
    result = group(values)
    result.update({"label": label, "corner_error": sum(errors)/len(errors) if errors else None,
                   "groups": [{"name": k, **group([r for r in values if r["video"] == k])}
                              for k in sorted({r["video"] for r in values})]})
    return result


@app.get("/api/metrics")
def metrics():
    result = ROOT / "results"
    versions = [summarize(result/"evaluation_baseline"/"metrics.csv", "Baseline"),
                summarize(result/"evaluation_optimized"/"metrics.csv", "Multiméthode")]
    comparisons = []
    for r in rows(result/"experiments_preprocessing"/"comparison.csv"):
        comparisons.append({"method": r["method"], "iou": float(r["mean_iou"]),
                            "success": float(r["success_rate"]), "time_ms": float(r["time_ms"])})
    return {"versions": [v for v in versions if v is not None], "methods": comparisons,
            "scope": "Jeu de développement SmartDoc — résultats historiques du pipeline 1.0, pas du nouveau scanner Pro. Ils ne constituent pas un test indépendant."}

@app.post("/api/digital/docx")
def digital_word(draft: DigitalDraft):
    from .word_export import render_word
    if draft.review_required and not draft.reviewed:
        raise HTTPException(422,"Vérifiez les cellules et le texte avant export.")
    return Response(content=render_word(draft),media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
