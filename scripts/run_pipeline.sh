#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${PROJECT_ROOT}/config/config.yaml"
SKIP_INGEST=0
SKIP_OPTIMIZE=0
SKIP_VISUALIZE=0

usage() {
  cat <<'EOF'
Uso: bash scripts/run_pipeline.sh [opciones]

Ejecuta el pipeline completo de extremo a extremo desde la raíz del repositorio:
  make_dataset -> preprocess -> build_features -> train_model -> optimize -> predict_model -> visualize

Opciones:
  --config RUTA      Archivo YAML de configuración (por defecto: config/config.yaml)
  --skip-ingest      Omite src.data.make_dataset (reutiliza el último snapshot en data/raw/)
  --skip-optimize    Omite src.models.optimize (requiere champion ya exportado en models/trained/)
  --skip-visualize   Omite src.visualization.visualize
  -h, --help         Muestra esta ayuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      if [[ $# -lt 2 ]]; then
        echo "Error: --config requiere una ruta." >&2
        exit 2
      fi
      CONFIG_PATH="$2"
      shift 2
      ;;
    --skip-ingest)
      SKIP_INGEST=1
      shift
      ;;
    --skip-optimize)
      SKIP_OPTIMIZE=1
      shift
      ;;
    --skip-visualize)
      SKIP_VISUALIZE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: opción desconocida '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD="${PYTHON_BIN}"
elif [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  PYTHON_CMD="${PROJECT_ROOT}/.venv/bin/python"
elif [[ -x "${PROJECT_ROOT}/.venv/Scripts/python.exe" ]]; then
  PYTHON_CMD="${PROJECT_ROOT}/.venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_CMD="python"
else
  echo "Error: no se encontró un intérprete de Python." >&2
  exit 1
fi

run_step() {
  local label="$1"
  shift
  echo "==> ${label}"
  "${PYTHON_CMD}" -m "$@" --config "${CONFIG_PATH}"
}

cd "${PROJECT_ROOT}"

if [[ "${SKIP_INGEST}" -eq 0 ]]; then
  run_step "1/7 Ingesta de datos (src.data.make_dataset)" src.data.make_dataset
else
  echo "==> 1/7 Ingesta omitida (--skip-ingest)"
fi

run_step "2/7 Preprocesamiento causal (src.data.preprocess)" src.data.preprocess
run_step "3/7 Ingeniería de características (src.features.build_features)" src.features.build_features
run_step "4/7 Entrenamiento base (src.models.train_model)" src.models.train_model

if [[ "${SKIP_OPTIMIZE}" -eq 0 ]]; then
  run_step "5/7 Optimización Optuna y campeón (src.models.optimize)" src.models.optimize
else
  echo "==> 5/7 Optimización omitida (--skip-optimize)"
fi

run_step "6/7 Evaluación fuera de muestra (src.models.predict_model)" src.models.predict_model

if [[ "${SKIP_VISUALIZE}" -eq 0 ]]; then
  run_step "7/7 Figuras e interpretabilidad (src.visualization.visualize)" src.visualization.visualize
else
  echo "==> 7/7 Visualización omitida (--skip-visualize)"
fi

echo "Pipeline completado exitosamente."
