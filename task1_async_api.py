"""
Task 1 — Async Ingestion API (FastAPI):
- POST /ingest returns {task_id, status: "QUEUED"} immediately (HTTP 202)
- GET /ingest/{task_id} returns task status and ingestion summary
- Uses background ThreadPoolExecutor queue by default (zero external dependencies)
  so it works out-of-the-box on Windows without requiring Redis.
Run: uvicorn task1_async_api:app --port 8000
"""

import uuid
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from task1_ingestion import ingest_directory

app = FastAPI(title="Week 5 Assessment — Async Ingestion API")
executor = ThreadPoolExecutor(max_workers=2)
TASK_STORE: dict[str, dict] = {}


def _run_job(task_id: str):
    TASK_STORE[task_id]["status"] = "RUNNING"
    try:
        result = ingest_directory()
        TASK_STORE[task_id] = {"task_id": task_id, "status": "SUCCESS", "result": result}
    except Exception as exc:
        TASK_STORE[task_id] = {"task_id": task_id, "status": "FAILURE", "error": str(exc)}


@app.post("/ingest", status_code=202)
def enqueue_ingest():
    task_id = str(uuid.uuid4())
    TASK_STORE[task_id] = {"task_id": task_id, "status": "QUEUED"}
    executor.submit(_run_job, task_id)
    return JSONResponse(status_code=202, content={"task_id": task_id, "status": "QUEUED"})


@app.get("/ingest/{task_id}")
def get_status(task_id: str):
    return TASK_STORE.get(task_id, {"task_id": task_id, "status": "NOT_FOUND"})


@app.get("/health")
def health():
    return {"status": "ok"}
