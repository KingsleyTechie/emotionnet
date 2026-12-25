.PHONY: install dev test lint format serve demo webcam docker data train train-baseline evaluate

install:
	pip install -e ".[api]"

dev:
	pip install -e ".[dev,demo]"

test:
	pytest

lint:
	ruff check .

format:
	ruff format . && ruff check --fix .

serve:
	emotionnet serve --port 8000

demo:
	python app/gradio_app.py

webcam:
	emotionnet webcam

docker:
	docker compose up --build

data:
	python training/prepare_data.py --data-root data/facial-emotion-recognition2 --out data/split.csv

train:
	python training/train.py --split data/split.csv --out models

train-baseline:
	python training/train.py --split data/split.csv --out models/standard --recipe standard

evaluate:
	python training/evaluate.py --model models/efficientnetb0_emotion_best.keras --split data/split.csv
