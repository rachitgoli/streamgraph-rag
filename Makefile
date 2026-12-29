.PHONY: up down install simulate process serve test eval smoke ask demo
up:        ; docker compose up -d --wait
down:      ; docker compose down
install:   ; python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
simulate:  ; .venv/bin/python -m src.simulator.main
process:   ; .venv/bin/python -m src.processor.main
serve:     ; .venv/bin/uvicorn src.api.main:app --reload --port 8000
test:      ; .venv/bin/pytest -q
eval:      ; .venv/bin/python -m src.eval.run
smoke:     ; python3 -m src.smoke
ask:       ; @.venv/bin/python -m src.demo "$(Q)"
demo:      ; @.venv/bin/python -m src.demo
