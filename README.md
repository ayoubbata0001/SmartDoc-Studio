# SmartDoc Studio

Intelligent Document Perspective Correction & Digital Reconstruction.

## Présentation

SmartDoc Studio transforme des photographies de documents
en documents redressés, lisibles et exploitables numériquement.

## Fonctionnalités

- Détection automatique des contours et des quatre coins
- Correction de perspective avec OpenCV
- Amélioration de la qualité des images
- Reconnaissance OCR et Vision IA locale
- Reconstruction de textes et tableaux
- Export PDF et Word
- Laboratoire de traitement d'images

## Technologies

Python, OpenCV, NumPy, FastAPI, React, TypeScript,
Vite, Tesseract OCR, Ollama, Qwen3-VL, ReportLab
et python-docx.

## Architecture

Image → Prétraitement → Canny / Hough →
Détection des coins → Homographie →
Reconnaissance du contenu → PDF / Word

## Installation (macOS)

Prérequis : Python, Node.js, Ollama et Tesseract.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cd frontend
    npm ci
    cd ..
    bash start-smartdoc-local.sh

Application : http://127.0.0.1:5173

## Limites

Les modèles IA sont préentraînés.
La reconnaissance de documents complexes nécessite
une vérification humaine.
Les datasets volumineux ne sont pas inclus.

## Auteurs

- Ayoub Bata
- Marwan El Boudounti

Encadré par Mme Houda Orchi.
EMSI — 5e année Data & IA, 2026/2027.
