.PHONY: install test lint train serve evaluate demo docker
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check src tests
train:
	kags-drift train-all --clients 1200 --out-dir models
serve: train
	KAGS_MODEL_PATH_MULE=models/gbm_mule.joblib KAGS_MODEL_PATH_PAIR=models/gbm_pair.joblib \
	  kags-drift serve --model models/gbm.joblib
evaluate:
	kags-drift evaluate --domain all --clients 1200 --seeds 7 8 9 --out results
demo:
	kags-drift demo --html-out demo_out/console.html
docker:
	docker build -t kags-drift . && docker run --rm -p 8000:8000 kags-drift
