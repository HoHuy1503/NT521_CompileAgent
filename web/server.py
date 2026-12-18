"""
FastAPI backend for NT521 CompileAgent Interactive Web Demo.

Endpoints:
- GET  /                               -> Serves the interactive Web UI (web/static/index.html)
- GET  /api/health                     -> Checks Docker daemon, autocompiler:gcc13 image, and Local LLM server
- GET  /api/benchmark/projects         -> Lists 100 benchmark projects from configs/projects.json (for URL autofill)
- GET  /api/replay/list                -> Lists all replayable run logs from outputs/runs/
- GET  /api/replay/{run_name}/{fname}  -> Returns full parsed timeline, 4-layer verification & Dockerfile for a log
- POST /api/build                      -> Starts a Live Build job for any GitHub repo URL
- GET  /api/jobs                       -> Lists recent Live Build jobs
- GET  /api/jobs/{job_id}              -> Returns full snapshot of a Live Build job
- GET  /api/jobs/{job_id}/stream       -> SSE real-time stream of pipeline stages, steps, and verification
- POST /api/jobs/{job_id}/cancel       -> Cancels a running job and cleans up its Docker container
- POST /api/jobs/{job_id}/quick-run    -> Executes a compiled ELF binary inside the live container (`--help` / `--version`)
- GET  /api/jobs/{job_id}/artifact     -> Downloads a compiled ELF / .so / .a artifact
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import urllib.request
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from web.job_manager import JobManager
from web.log_parser import list_replay_logs, parse_log_file

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")
RUNS_DIR = os.path.join(REPO_ROOT, "outputs", "runs")

app = FastAPI(
    title="NT521 CompileAgent — Interactive Web Demo",
    description="Real-time Multi-Agent C/C++ Build Pipeline, 4-Layer ELF Verifier & Replay Dashboard",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

job_manager = JobManager()


def _load_projects_catalog() -> List[Dict[str, Any]]:
    path = os.path.join(CONFIGS_DIR, "projects.json")
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _projects_map() -> Dict[str, dict]:
    return {str(p.get("name", "")).lower(): p for p in _load_projects_catalog() if p.get("name")}


def _check_docker_health() -> Dict[str, Any]:
    try:
        info = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
        daemon_ok = info.returncode == 0
    except Exception:
        daemon_ok = False

    image_ok = False
    if daemon_ok:
        try:
            img = subprocess.run(
                ["docker", "images", "-q", "autocompiler:gcc13"],
                capture_output=True,
                text=True,
                timeout=5,
                stdin=subprocess.DEVNULL,
            )
            image_ok = bool((img.stdout or "").strip())
        except Exception:
            image_ok = False
    return {"daemon_ok": daemon_ok, "image_ok": image_ok, "image": "autocompiler:gcc13"}


def _check_llm_health() -> Dict[str, Any]:
    try:
        from compile_agent.config import resolve_llm_config

        cfg = resolve_llm_config()
        base_url = cfg["base_url"]
        model = cfg["master_model"]
        provider = cfg["provider"]
    except Exception:
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1").rstrip("/")
        model = os.getenv("MASTER_MODEL", "Qwen3.8-27B-UD-Q4_K_M")
        provider = os.getenv("LLM_PROVIDER", "llamacpp")

    online = False
    try:
        req = urllib.request.Request(f"{base_url}/models", method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=2.5) as resp:
            online = 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        online = False

    return {
        "online": online,
        "provider": provider,
        "base_url": base_url,
        "model": model,
    }


class BuildRequest(BaseModel):
    repo_url: str = Field(..., min_length=5, description="GitHub repository HTTPS URL")
    project_name: str = Field(default="", description="Optional custom project name")
    target_files: List[str] = Field(default_factory=list, description="Optional target binaries (leave empty for Auto-Discovery)")
    disable_navigator: bool = False
    disable_error_solver: bool = False
    keep_container: bool = True
    max_iterations: int = Field(default=30, ge=5, le=40)


class QuickRunRequest(BaseModel):
    artifact: str = Field(..., min_length=1, description="Relative path of ELF binary inside /work")
    args: str = Field(default="--help", description="CLI arguments passed to the binary")


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/health")
def api_health():
    return {
        "docker": _check_docker_health(),
        "llm": _check_llm_health(),
        "replay_available": os.path.isdir(RUNS_DIR),
    }


@app.get("/api/benchmark/projects")
def api_benchmark_projects():
    return {"projects": _load_projects_catalog()}


@app.get("/api/replay/list")
def api_replay_list():
    items = list_replay_logs(RUNS_DIR, projects_map=_projects_map())
    runs = sorted({item["run"] for item in items})
    return {"runs": runs, "items": items, "total": len(items)}


@app.get("/api/replay/{run_name}/{filename}")
def api_replay_detail(run_name: str, filename: str):
    if ".." in run_name or ".." in filename or "/" in run_name or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid log identifier")
    fp = os.path.join(RUNS_DIR, run_name, filename)
    if not os.path.isfile(fp):
        raise HTTPException(status_code=404, detail="Log file not found")
    return parse_log_file(fp, projects_map=_projects_map())


@app.post("/api/build")
def api_start_build(req: BuildRequest):
    url = req.repo_url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="URL repo phải bắt đầu bằng https:// hoặc http://")

    # Auto-fill target_files from projects.json if user left them empty and URL matches
    targets = list(req.target_files)
    proj_name = req.project_name.strip()
    if not targets:
        norm_url = url.rstrip("/").removesuffix(".git").lower()
        for p in _load_projects_catalog():
            p_url = str(p.get("url", "")).rstrip("/").removesuffix(".git").lower()
            if p_url == norm_url:
                targets = list(p.get("files") or [])
                if not proj_name:
                    proj_name = str(p.get("name", ""))
                break

    job = job_manager.start_job(
        repo_url=url,
        project_name=proj_name,
        target_files=targets,
        disable_navigator=req.disable_navigator,
        disable_error_solver=req.disable_error_solver,
        keep_container=req.keep_container,
        max_iterations=req.max_iterations,
    )
    return job.to_summary()


@app.get("/api/jobs")
def api_list_jobs():
    return {"jobs": job_manager.list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_summary()


@app.get("/api/jobs/{job_id}/stream")
async def api_stream_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    q = job.subscribe()

    async def event_generator():
        try:
            # Send initial snapshot immediately so late subscribers catch up
            snapshot = json.dumps({"type": "snapshot", "data": job.to_summary()}, ensure_ascii=False)
            yield f"data: {snapshot}\n\n"
            if job.status in ("completed", "failed", "cancelled"):
                return
            while True:
                try:
                    msg = await asyncio.to_thread(q.get, True, 1.0)
                    yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    if msg.get("type") in ("done", "error"):
                        break
                except queue.Empty:
                    if job.status in ("completed", "failed", "cancelled"):
                        break
                    yield ": keep-alive\n\n"
        finally:
            job.unsubscribe(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    ok = job_manager.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"cancelled": True, "job_id": job_id}


@app.post("/api/jobs/{job_id}/quick-run")
def api_quick_run(job_id: str, req: QuickRunRequest):
    try:
        return job_manager.quick_run_artifact(job_id, req.artifact, req.args)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except RuntimeError as err:
        raise HTTPException(status_code=409, detail=str(err))
    except subprocess.TimeoutExpired:
        return {
            "command": f"{req.artifact} {req.args}".strip(),
            "exit_code": 124,
            "stdout": "",
            "stderr": "Command timed out after 10 seconds.",
        }


@app.get("/api/jobs/{job_id}/artifact")
def api_download_artifact(job_id: str, path: str = Query(..., min_length=1)):
    try:
        host_path = job_manager.resolve_artifact_host_path(job_id, path)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err))
    return FileResponse(host_path, filename=os.path.basename(host_path), media_type="application/octet-stream")


@app.get("/api/jobs/{job_id}/dockerfile", response_class=PlainTextResponse)
def api_download_dockerfile(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return PlainTextResponse(
        job.dockerfile or "# Dockerfile not generated yet\n",
        headers={"Content-Disposition": f'attachment; filename="Dockerfile.{job.project_name}"'},
    )
