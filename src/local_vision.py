"""Private, on-device image transcription using an explicitly local Ollama model."""
import base64
import math
import os
import json

import httpx
from pydantic import ValidationError
from .structured_models import StructuredVisionPage, StructureScan, BranchLabels, RegionVerdict, GridCells, VisionTable, STRUCTURE_ONLY, STRUCTURED_INSTRUCTIONS, structured_schema
from .vision_ocr import VisionPage, INSTRUCTIONS, _schema

BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3-vl:4b-instruct"
MODELS = {"qwen3-vl:2b-instruct", DEFAULT_MODEL, "qwen3-vl:8b-instruct"}

def model_name():
    return os.environ.get("SMARTDOC_LOCAL_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

def status(*, transport=None):
    model = model_name()
    if model not in MODELS:
        return False, "Modèle non pris en charge : choisissez Qwen3-VL 2b, 4b ou 8b instruct."
    try:
        with httpx.Client(timeout=1.5, trust_env=False, follow_redirects=False, transport=transport) as client:
            response = client.get(BASE_URL + "/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
            found = any(
                (m.get("name")==model or m.get("model")==model)
                and not m.get("remote_model") and not m.get("remote_host")
                for m in models if isinstance(m, dict)
            )
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return False, "Ollama indisponible. Lancez ollama serve dans un terminal séparé."
    if not found:
        return False, f"Modèle local absent. Exécutez : ollama pull {model}"
    return True, f"Vision IA locale prête ({model}). Pas de clé API ni d'envoi cloud."

def transcribe(image_png: bytes, language="auto", *, transport=None, structured=True, structure_only=False, allow_empty=False, focus="", branch_count=0, drawing=False, grid_shape=None, region_check=False, fast=False):
    if language not in ("auto", "eng", "fra"):
        raise ValueError("Langue invalide.")
    ready, message = status(transport=transport)
    if not ready:
        raise RuntimeError(message)
    if branch_count and not 1<=branch_count<=24:
        raise ValueError("Nombre de colonnes invalide.")
    body = {
        "model": model_name(),
        "messages": [
            {"role": "system", "content": STRUCTURE_ONLY if structure_only else STRUCTURED_INSTRUCTIONS if structured else INSTRUCTIONS},
            {"role": "user",
             "content": (("Find the tables, diagrams, boxed labels and pictures. Ignore ordinary text. " + focus) if structure_only else "Transcribe the entire document exactly. Preserve the original language, spelling, punctuation, digits, and reading order. Language hint: " + language + (". Return JSON with lines, tables and figures." if structured else ". Return JSON with text lines only.") + " Mark unreadable content [illisible]. " + focus),
             "images": [base64.b64encode(image_png).decode("ascii")]},
        ],
        "stream": False,
        "format": structured_schema(StructureScan) if structure_only else structured_schema() if structured else _schema(),
        "options": {"temperature": 0, "num_ctx": 12288, "num_predict": 8192},
        "keep_alive": "30m",
    }
    if branch_count:
        body["format"]=structured_schema(BranchLabels)
        body["messages"][0]["content"]=("You are transcribing a close-up of a diagram. There are exactly "+str(branch_count)+
            " separate boxed headings across the top, each connected to its accompanying labels below. For each COLUMN from left to right, copy all visible handwriting in its box into heading, and all its connected words below into below. Keep spelling, accents, numbers and line breaks. Mark unreadable words [illisible]. Do not translate or invent. Return the columns only, no coordinates or other text.")
        body["messages"][1]["content"]="Read the "+str(branch_count)+" columns from left to right. Each column must contain heading and below."
        body["options"]["num_predict"]=2048
    if region_check:
        body["format"]=structured_schema(RegionVerdict)
        body["messages"][0]["content"]="Classify the dominant content in this image crop. A table has author-drawn cell borders or multiple rows of semantically aligned column data. Never count background notebook ruling, graph paper, printed stationery, ordinary text, or underlines as a table. A flowchart or separate connected boxes is a diagram. Paragraphs and lists are prose. When uncertain return uncertain. Return ONLY kind."
        body["messages"][1]["content"]="What is the dominant content of this crop?"
        body["options"]["num_predict"]=64
    if grid_shape:
        nr,nc=grid_shape
        if not (1<=nr<=100 and 1<=nc<=24 and nr*nc<=1200):raise ValueError("Dimensions invalides.")
        body["format"]=structured_schema(GridCells)
        body["messages"][0]["content"]="Read a table literally, one row at a time. Preserve the original language, symbols, numbers, and empty cells. Use [illisible] for unreadable values. No commentary, coordinates, invention or translation."
        body["messages"][1]["content"]=f"Return exactly {nr} rows, each containing exactly {nc} column values, from left to right. "+focus
    if drawing:
        from .vector_art import Drawing
        body["format"]=structured_schema(Drawing)
        body["messages"][0]["content"]="Reconstruct diagrams, plots, logos, technical sketches, geometric figures and charts as editable primitives. Use multiple connected line segments for curves, and rects for bars. Preserve axes, ticks, legend, and labels where readable.  Coordinates x,y and u,v in 0..1000 from top left, bounding box of rect, ellipse, text or endpoints of line, arrow. Use hex colors for strokes and text; fill is a hex color for filled shapes or an empty string for no fill. Keep accurate labels in original language. Use empty label on lines. For photographs, text paragraphs, notebook ruling, tables, or uncertain complex drawings, return an empty shapes array. Never invent a representation."
        body["messages"][1]["content"]="Return only the shapes of the actual illustration."
    if fast:
        body["options"]["num_predict"] = 3200
    try:
        with httpx.Client(timeout=httpx.Timeout(120.0 if fast else 600.0, connect=5.0), trust_env=False,
                          follow_redirects=False, transport=transport) as client:
            response = client.post(BASE_URL + "/api/chat", json=body)
    except httpx.TimeoutException as exc:
        raise RuntimeError("Délai OCR local dépassé. Essayez une image plus nette, une page à la fois, ou le modèle 2b.") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError("Ollama indisponible. Vérifiez le terminal du moteur local.") from exc
    if response.status_code != 200:
        hint = {404:"Téléchargez le modèle avec ollama pull.", 500:"Vérifiez la mémoire disponible et le terminal Ollama ; essayez le modèle 2b.", 503:"Le moteur local est occupé ou indisponible."}.get(response.status_code, "Vérifiez le terminal Ollama.")
        raise RuntimeError(f"Vision locale : erreur HTTP {response.status_code}. {hint}")
    try:
        payload = response.json()
        if payload.get("done") is not True or payload.get("done_reason") not in (None, "stop"):
            raise RuntimeError("Transcription locale interrompue ou trop longue. Divisez le document en zones plus petites.")
        if region_check:return RegionVerdict.model_validate_json(payload["message"]["content"])
        if drawing:return Drawing.model_validate_json(payload["message"]["content"])
        if grid_shape:
            grid=GridCells.model_validate_json(payload["message"]["content"])
            if len(grid.rows)!=nr or any(len(r)!=nc for r in grid.rows):
                raise RuntimeError("Dimensions du tableau non respectées.")
            return grid
        parsed = (BranchLabels if branch_count else StructureScan if structure_only else StructuredVisionPage if structured else VisionPage).model_validate_json(payload["message"]["content"])
    except (KeyError, TypeError, AttributeError, ValidationError, json.JSONDecodeError) as exc:
        raise RuntimeError("La vision locale n'a pas fourni une transcription structurée valide. Réessayez ou choisissez OCR local pour les imprimés.") from exc
    if branch_count:
        if len(parsed.columns)!=branch_count or not any(c.heading.strip() or c.below.strip() for c in parsed.columns):
            raise RuntimeError("Lecture des encadrés incomplète.")
        return StructureScan(tables=[VisionTable(x=0,y=0,width=1000,height=1000,layout="branches",rows=[[c.heading for c in parsed.columns],[c.below for c in parsed.columns]],header_rows=1,uncertain=True)])
    if structure_only:
        return parsed
    if not allow_empty and not any(line.text.strip() for line in parsed.lines) and not getattr(parsed,"tables",[]) and not getattr(parsed,"figures",[]):
        raise ValueError("Aucun texte identifiable sur cette image.")
    if len(parsed.lines) > 1500:
        raise ValueError("Page trop complexe. Traitez une page ou zone à la fois.")
    for line in parsed.lines:
        if not all(math.isfinite(value) for value in (line.x, line.y, line.width, line.height)):
            raise ValueError("Coordonnées IA non valides.")
        if len(line.text) > 3000:
            raise ValueError("Ligne trop longue. Divisez le document en zones plus petites.")
    return parsed
