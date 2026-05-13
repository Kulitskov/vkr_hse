# News Aggregator — ВКР

## Запустить сервис

```bash
# через Docker (CPU)
docker compose up --build

# Или через Docker (GPU)
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 \
             -t news-aggregator:gpu .
             
docker run --gpus all -p 8000:8000 \
  -v $(pwd)/../models_weights:/app/models_weights \
  news-aggregator:gpu
```

## Обучение моделей

```bash
cd training/
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_data.py
python -m _common.load_real

python scripts/fetch_models.py    

python -m _common.eval_classification ru   &&   python -m _common.eval_classification en
python -m _common.eval_clustering ru        &&   python -m _common.eval_clustering en
```

## Скачать веса моделей в `models_weights/`:

```bash
cd service
pip install -r requirements.txt
python scripts/fetch_models.py 
```
