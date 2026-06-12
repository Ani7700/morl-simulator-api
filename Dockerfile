# Minimal image to run the MORL simulator API (server.py).
# Works on Render, Railway, Fly.io, and Hugging Face Spaces (Docker SDK).
FROM python:3.11-slim

WORKDIR /app

# Only the API dependencies (fastapi + uvicorn + numpy) — NOT the heavy
# training stack (torch/wandb/etc.) in requirements.txt.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code the API needs at runtime.
COPY server.py diseases.py ./
COPY simulators ./simulators

# Hosts inject the port via $PORT; default to 8000 for local `docker run`.
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
