.PHONY: up down logs backend frontend test api

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

backend:
	cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	cd frontend && npm run dev

test:
	cd backend && python -m pytest -q

api:
	curl -s localhost:8000/api/health | python3 -m json.tool
