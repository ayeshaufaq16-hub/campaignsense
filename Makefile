.PHONY: setup test eval dev-backend dev-frontend demo-cache

setup:
	cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
	cd frontend && npm install

test:
	cd backend && .venv/bin/ruff check . && .venv/bin/mypy campaignsense && .venv/bin/pytest --cov

eval:
	backend/.venv/bin/python eval/run_eval.py

dev-backend:
	cd backend && .venv/bin/uvicorn campaignsense.api:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

demo-cache:
	backend/.venv/bin/python data/build_demo_cache.py
