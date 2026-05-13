set -e

WEIGHTS_DIR="${WEIGHTS_DIR:-/app/models_weights}"

echo "[entrypoint] WEIGHTS_DIR=${WEIGHTS_DIR}"

need_fetch=0
for d in embedder rubert_tiny2 distilbert_base_uncased xlmr_zeroshot; do
    if [ ! -d "${WEIGHTS_DIR}/${d}" ] || [ -z "$(ls -A "${WEIGHTS_DIR}/${d}" 2>/dev/null)" ]; then
        need_fetch=1
        break
    fi
done

if [ "$need_fetch" = "1" ]; then
    echo "[entrypoint] some weights are missing — running fetch_models.py"
    python scripts/fetch_models.py --weights-dir "${WEIGHTS_DIR}"
else
    echo "[entrypoint] all HF weights present — skipping fetch"
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000 "$@"
