# MLOps-MCP-Lab

End-to-end MLOps pipeline for **Telco Customer Churn** prediction, combining reproducible data/experiment tracking, automated CI/CD, Docker containerization, and a unified **FastAPI + FastMCP** serving layer deployed on **Render**.

## Live Deployment

- **Base URL:** `[https://mlops-mcp-lab.onrender.com](https://mlops-mcp-lab.onrender.com)`
- **Health check:** `GET [https://mlops-mcp-lab.onrender.com/health](https://mlops-mcp-lab.onrender.com/health)`
- **Interactive API docs (Swagger):** `[https://mlops-mcp-lab.onrender.com/docs](https://mlops-mcp-lab.onrender.com/docs)`
- **MCP endpoint (Streamable HTTP):** `[https://mlops-mcp-lab.onrender.com/mcp](https://mlops-mcp-lab.onrender.com/mcp)`

> *Note: On Render's free tier, the service spins down after inactivity; the first request after idle time may take 30–60 seconds.*

## Architecture

1. **Data & Experiment Tracking (Phase 1)**
   - Dataset versioned with **DVC** (`data/dataset.csv`).
   - Training pipeline (`train.py`) built with **scikit-learn**, metrics and parameters logged locally with **MLflow** (`mlflow.db`), and exported model artifact saved in `models/model.joblib`.
2. **Serving Layer (Phase 2)**
   - `predictor.py`: shared inference module that loads `models/model.joblib` once into memory.
   - `app.py`: unified **FastAPI** (`/health`, `/predict`) and **FastMCP** (`/mcp`) server with Pydantic input validation.
3. **Quality Assurance & CI/CD (Phase 3)**
   - Automated test suite in `tests/test_app.py` executed via `pytest` (validates `/health`, valid `/predict` `200`, invalid `/predict` `422`).
   - **GitHub Actions** workflow (`.github/workflows/ci.yml`) running `pytest` and verifying the Docker image build on every push.
4. **Containerization & Cloud Deployment (Phase 4)**
   - `Dockerfile` based on `python:3.13-slim` with pinned, Linux-compatible `requirements.txt`.
   - Deployed automatically from GitHub `main` branch to **Render**.

## Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest -v

# Start server locally
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Run with Docker

```bash
docker build -t mlops-mcp-lab .
docker run --rm -p 8000:8000 mlops-mcp-lab
```

Then open `http://localhost:8000/health` or `http://localhost:8000/docs`.
