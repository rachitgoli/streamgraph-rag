.PHONY: up down install simulate serve test eval
up:        ; docker compose up -d
down:      ; docker compose down
install:   ; python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
simulate:  ; .venv/bin/python -m src.simulator.main
serve:     ; .venv/bin/uvicorn src.api.main:app --reload --port 8000
test:      ; .venv/bin/pytest -q
eval:      ; .venv/bin/python -m src.eval.run
