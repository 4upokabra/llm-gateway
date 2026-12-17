.PHONY: up down logs test lint fmt eval bench

KEY ?= dev-key-change-me

up:
	cp -n .env.example .env || true
	docker compose up -d --build

down:
	docker compose down -v

logs:
	docker compose logs -f gateway

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .
	mypy gateway mockllm

fmt:
	ruff format .
	ruff check --fix .

eval:
	python eval/rag_eval.py --embedder hashing
	python eval/rag_eval.py --embedder fastembed

bench: up
	./scripts/bench.sh
	python scripts/report.py results

# Quick manual checks against the running stack
chat:
	curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer $(KEY)" \
	  -H "Content-Type: application/json" \
	  -d '{"model": "auto", "messages": [{"role": "user", "content": "Привет!"}]}'
