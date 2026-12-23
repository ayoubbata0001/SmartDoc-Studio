#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT"
MODEL="${SMARTDOC_LOCAL_MODEL:-qwen3-vl:4b-instruct}"
case "$MODEL" in
  qwen3-vl:2b-instruct|qwen3-vl:4b-instruct|qwen3-vl:8b-instruct) ;;
  *) echo "Modèle non pris en charge : $MODEL" >&2; exit 1;;
esac
export SMARTDOC_LOCAL_MODEL="$MODEL"
export OLLAMA_NO_CLOUD=1
export OLLAMA_HOST=127.0.0.1:11434
unset OPENAI_API_KEY
if ! command -v ollama >/dev/null; then echo "Installez Ollama : brew install ollama"; exit 1; fi
if ! command -v node >/dev/null || [[ ! -f frontend/node_modules/vite/bin/vite.js ]]; then echo "Installez d'abord les dépendances frontend : cd frontend && npm install"; exit 1; fi
if [[ ! -x .venv/bin/python ]]; then echo "Environnement Python .venv introuvable."; exit 1; fi
for port in 8000 5173 11434; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port déjà utilisé. Arrêtez l'ancien serveur dans son terminal (Ctrl+C)."
    lsof -nP -iTCP:"$port" -sTCP:LISTEN
    echo "Aucun processus existant n'a été arrêté automatiquement."
    exit 1
  fi
done
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Démarrage d'Ollama en mode local..."
ollama serve &
PIDS+=("$!")
ready=0
for i in $(seq 1 45); do
  if curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then echo "Ollama n'a pas démarré."; exit 1; fi
if ! ollama list | awk 'NR>1 {print $1}' | grep -Fxq "$MODEL"; then
  echo "Premier lancement : téléchargement du modèle $MODEL (plusieurs Go, une seule fois)."
  ollama pull "$MODEL"
fi
echo "Démarrage du backend et de l'interface..."
.venv/bin/python -m uvicorn src.web_api:app --host 127.0.0.1 --port 8000 &
PIDS+=("$!")
(
  cd frontend
  exec node node_modules/vite/bin/vite.js --host 127.0.0.1
) &
PIDS+=("$!")
ready=0
for i in $(seq 1 45); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/api/health >/dev/null 2>&1 && curl -fsS --max-time 2 http://127.0.0.1:5173/ >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then echo "SmartDoc n'a pas démarré correctement : consultez les messages d'erreur."; exit 1; fi
echo "SmartDoc prêt : http://127.0.0.1:5173/"
echo "Gardez ce terminal ouvert. Ctrl+C arrête les trois services."
if command -v open >/dev/null; then open http://127.0.0.1:5173/ || true; fi
while true; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then echo "Un service s'est arrêté. Consultez les erreurs ci-dessus."; exit 1; fi
  done
  sleep 2
done
