"""
Background job manager for Live Build sessions in NT521 CompileAgent Web Demo.

Runs the real `MasterAgent` + `CompileNavigator` + `ErrorSolver` + `InteractiveDockerShell`
pipeline in a background thread, streams structured events over SSE queues, and keeps
the working copy / container alive (optionally) so users can inspect binaries, run
`--help`/`--version` live inside the container, and download compiled ELF artifacts.
"""

from __future__ import annotations

import logging
import os
import posixpath
import queue
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from web.log_parser import (
    enrich_verification,
    extract_observation_meta,
    parse_react_response,
    synthesize_dockerfile,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def _derive_project_name(repo_url: str, custom_name: str = "") -> str:
    if custom_name.strip():
        return re.sub(r"[^a-zA-Z0-9._-]", "_", custom_name.strip())
    cleaned = repo_url.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    tail = cleaned.split("/")[-1] if "/" in cleaned else cleaned
    return re.sub(r"[^a-zA-Z0-9._-]", "_", tail) or f"repo_{uuid.uuid4().hex[:6]}"


def _force_rmtree(path: str) -> None:
    if not path or not os.path.exists(path):
        return

    def _on_error(func, func_path, _exc_info):
        try:
            os.chmod(func_path, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        try:
            func(func_path)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_error)
    else:
        shutil.rmtree(path, onerror=_on_error)


@dataclass
class BuildJob:
    job_id: str
    repo_url: str
    project_name: str
    target_files: List[str] = field(default_factory=list)
    disable_navigator: bool = False
    disable_error_solver: bool = False
    keep_container: bool = True
    max_iterations: int = 30
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "init"  # init | clone | navigator | build | verify | done
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: str = ""
    steps: List[Dict[str, Any]] = field(default_factory=list)
    verification: Optional[Dict[str, Any]] = None
    dockerfile: str = ""
    snapshot_count: int = 0
    local_path: Optional[str] = None
    container_id: Optional[str] = None
    _shell: Any = None
    _cancel_event: threading.Event = field(default_factory=threading.Event)
    _subscribers: List[queue.Queue] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def publish(self, event_type: str, data: Dict[str, Any]) -> None:
        payload = {"type": event_type, "data": data, "ts": round(time.time(), 3)}
        with self._lock:
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                if q in self._subscribers:
                    self._subscribers.remove(q)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def to_summary(self) -> Dict[str, Any]:
        elapsed = 0.0
        if self.started_at:
            end = self.finished_at or time.time()
            elapsed = round(end - self.started_at, 2)
        return {
            "job_id": self.job_id,
            "repo_url": self.repo_url,
            "project": self.project_name,
            "target_files": self.target_files,
            "disable_navigator": self.disable_navigator,
            "disable_error_solver": self.disable_error_solver,
            "keep_container": self.keep_container,
            "status": self.status,
            "stage": self.stage,
            "elapsed_seconds": elapsed,
            "snapshot_count": self.snapshot_count,
            "steps_count": len(self.steps),
            "steps": self.steps,
            "verification": self.verification,
            "dockerfile": self.dockerfile,
            "container_alive": bool(self.container_id and self._shell is not None),
            "artifacts_available": bool(self.local_path and os.path.isdir(self.local_path)),
            "error": self.error,
        }

    def cleanup_resources(self, remove_workspace: bool = False) -> None:
        with self._lock:
            shell = self._shell
            self._shell = None
            self.container_id = None
        if shell is not None:
            try:
                shell.__exit__(None, None, None)
            except Exception as exc:
                logging.warning("[WebDemo] Failed to close container for %s: %s", self.job_id, exc)
        if remove_workspace and self.local_path and os.path.exists(self.local_path):
            try:
                _force_rmtree(self.local_path)
                self.local_path = None
            except Exception as exc:
                logging.warning("[WebDemo] Failed to clean workspace %s: %s", self.local_path, exc)


class JobManager:
    """Thread-safe manager for live CompileAgent Web Demo builds."""

    def __init__(self, dataset_dir: Optional[str] = None, log_dir: Optional[str] = None):
        self.dataset_dir = dataset_dir or os.path.join(REPO_ROOT, "dataset")
        self.log_dir = log_dir or os.path.join(REPO_ROOT, "outputs", "runs", "web_demo")
        os.makedirs(self.dataset_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        self._jobs: Dict[str, BuildJob] = {}
        self._lock = threading.RLock()

    def get_job(self, job_id: str) -> Optional[BuildJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_summary() for j in jobs[:20]]

    def start_job(
        self,
        repo_url: str,
        project_name: str = "",
        target_files: Optional[List[str]] = None,
        disable_navigator: bool = False,
        disable_error_solver: bool = False,
        keep_container: bool = True,
        max_iterations: int = 30,
    ) -> BuildJob:
        # Clean up previous kept containers so we don't leak Docker containers
        with self._lock:
            for existing in self._jobs.values():
                if existing.status in ("completed", "failed", "cancelled") and existing._shell is not None:
                    existing.cleanup_resources(remove_workspace=False)

        job_id = uuid.uuid4().hex[:12]
        proj = _derive_project_name(repo_url, project_name)
        job = BuildJob(
            job_id=job_id,
            repo_url=repo_url.strip(),
            project_name=proj,
            target_files=[t.strip() for t in (target_files or []) if t.strip()],
            disable_navigator=disable_navigator,
            disable_error_solver=disable_error_solver,
            keep_container=keep_container,
            max_iterations=max(5, min(int(max_iterations or 30), 40)),
        )
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return job

    def cancel_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        job._cancel_event.set()
        if job.status in ("queued", "running"):
            job.status = "cancelled"
            job.finished_at = time.time()
            job.publish("status", {"status": "cancelled", "stage": job.stage})
        job.cleanup_resources(remove_workspace=False)
        return True

    def quick_run_artifact(self, job_id: str, rel_path: str, args: str = "--help") -> Dict[str, Any]:
        """Run a compiled ELF executable inside the live Docker container to prove it works."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError("Job not found")
        if not job.container_id or job._shell is None:
            raise RuntimeError("Container đã đóng. Hãy bật 'Giữ container sau build' khi chạy Live Build.")

        norm_rel = rel_path.replace("\\", "/").lstrip("/")
        if ".." in norm_rel.split("/"):
            raise ValueError("Invalid artifact path")

        container_fp = f"/work/{norm_rel}"
        # Build LD_LIBRARY_PATH including all built .so dirs
        lib_dirs = ["/work", posixpath.dirname(container_fp)]
        if job.verification:
            for art in job.verification.get("all_artifacts") or []:
                base = posixpath.basename(art)
                if base.endswith(".so") or ".so." in base:
                    d = posixpath.dirname(f"/work/{art.lstrip('/')}")
                    if d and d not in lib_dirs:
                        lib_dirs.append(d)
        ld_path = ":".join(lib_dirs)

        arg_tokens = shlex.split(args) if args.strip() else []
        safe_args = " ".join(shlex.quote(tok) for tok in arg_tokens)
        cmd = (
            f'LD_LIBRARY_PATH="{ld_path}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}" '
            f'timeout 10 "{container_fp}" {safe_args}'
        )
        proc = subprocess.run(
            ["docker", "exec", "-w", "/work", job.container_id, "/bin/bash", "-c", cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            stdin=subprocess.DEVNULL,
        )
        return {
            "command": f"{container_fp} {args}".strip(),
            "exit_code": proc.returncode,
            "stdout": (proc.stdout or "")[:8000],
            "stderr": (proc.stderr or "")[:4000],
        }

    def resolve_artifact_host_path(self, job_id: str, rel_path: str) -> str:
        job = self.get_job(job_id)
        if not job or not job.local_path:
            raise FileNotFoundError("Workspace not available for this job")
        norm_rel = rel_path.replace("\\", "/").lstrip("/")
        if ".." in norm_rel.split("/"):
            raise ValueError("Invalid path")
        full = os.path.abspath(os.path.join(job.local_path, norm_rel))
        base = os.path.abspath(job.local_path)
        if not full.startswith(base + os.sep) or not os.path.isfile(full):
            raise FileNotFoundError("Artifact file not found")
        return full

    def _run_job(self, job: BuildJob) -> None:
        job.status = "running"
        job.started_at = time.time()
        job.stage = "clone"
        job.publish("stage", {"stage": "clone", "message": f"Đang clone {job.repo_url} và khởi tạo môi trường Docker..."})

        shell = None
        try:
            # Lazy-import compile_agent modules so server starts even if optional deps are absent
            from langchain.agents import Tool, create_react_agent
            from langchain.prompts import PromptTemplate

            from compile_agent import config as cfg
            from compile_agent.agent.error_solver import ErrorSolver
            from compile_agent.agent.executor import (
                CompilationAgentExecutor,
                SafeReActSingleInputOutputParser,
            )
            from compile_agent.agent.navigator import CompileNavigator
            from compile_agent.infra.docker_tools import InteractiveDockerShell
            from compile_agent.infra.downloader import copy_project, download_project
            from compile_agent.reporting.logs import (
                find_compiled_artifacts,
                is_compiled,
                save_logs,
                smoke_check_artifact,
                snapshot_existing_artifacts,
            )

            proj_path = os.path.join(self.dataset_dir, job.project_name)
            if not os.path.exists(proj_path) or not os.listdir(proj_path):
                download_project(job.repo_url, proj_path, cfg.PROXY if getattr(cfg, "USE_PROXY", False) else None)
            if job._cancel_event.is_set():
                return

            local_path = copy_project(proj_path, dest_parent_dir=self.dataset_dir)
            job.local_path = local_path
            pre_existing = snapshot_existing_artifacts(local_path)
            job.snapshot_count = len(pre_existing)
            job.publish(
                "info",
                {
                    "message": f"Đã tạo bản sao cô lập và snapshot {len(pre_existing)} tệp nhị phân có sẵn.",
                    "snapshot_count": len(pre_existing),
                },
            )

            stuck_timeout = max(30, int(os.getenv("SHELL_STUCK_TIMEOUT", "240") or "240"))
            shell = InteractiveDockerShell(
                local_path=local_path,
                stuck_timeout=stuck_timeout,
                cmd_timeout=1200,
                use_proxy=getattr(cfg, "USE_PROXY", False),
                pre_exec=getattr(cfg, "USE_PROXY", False),
            )
            shell.__enter__()
            job._shell = shell
            job.container_id = getattr(shell, "container_id", None)

            job.stage = "navigator" if not job.disable_navigator else "build"
            job.publish(
                "stage",
                {
                    "stage": job.stage,
                    "container_id": (job.container_id or "")[:12],
                    "message": f"Container Docker sẵn sàng ({(job.container_id or '')[:12]}). Bắt đầu vòng lặp Multi-Agent...",
                },
            )

            llm = cfg.create_chat_llm()
            nav = CompileNavigator(local_path=local_path, project_name=job.project_name)
            solver = ErrorSolver(project_name=job.project_name)

            tools = [
                Tool(
                    name="Shell",
                    description=shell.execute_command.__doc__,
                    func=shell.execute_command,
                )
            ]
            if not job.disable_navigator:
                tools.append(
                    Tool(
                        name="CompileNavigator",
                        description=nav.get_instructions.__doc__,
                        func=nav.get_instructions,
                    )
                )
            if not job.disable_error_solver:
                tools.append(
                    Tool(
                        name="ErrorSolver",
                        description=solver.discussion.__doc__,
                        func=solver.discussion,
                    )
                )

            prompt = PromptTemplate.from_template(cfg.template)
            question = cfg.build_decision_question(
                job.project_name,
                disable_navigator=job.disable_navigator,
                disable_error_solver=job.disable_error_solver,
            )

            agent = create_react_agent(
                llm=llm,
                tools=tools,
                prompt=prompt,
                output_parser=SafeReActSingleInputOutputParser(),
                stop_sequence=cfg.resolve_react_stop_sequences(),
            )
            agent_max_execution_time = max(
                60, int(os.getenv("AGENT_MAX_EXECUTION_TIME", "1800") or "1800")
            )
            executor = CompilationAgentExecutor(
                agent=agent,
                tools=tools,
                verbose=True,
                return_intermediate_steps=True,
                max_iterations=job.max_iterations,
                max_execution_time=agent_max_execution_time,
                handle_parsing_errors=True,
            )

            res = {
                "final_answer": "",
                "intermediate_steps": [],
                "output": "",
                "run_id": job.job_id,
            }

            for chunk in executor.iter({"input": question}, include_run_info=True):
                if job._cancel_event.is_set():
                    return
                if "intermediate_step" in chunk:
                    istep = chunk["intermediate_step"]
                    pairs = istep if isinstance(istep, list) else [istep]
                    for action_obj, obs in pairs:
                        res["intermediate_steps"].append((action_obj, obs))
                        raw_log = getattr(action_obj, "log", "")
                        parsed = parse_react_response(raw_log)
                        tool_name = getattr(action_obj, "tool", "") or parsed["action"] or "Shell"
                        tool_input = getattr(action_obj, "tool_input", "") or parsed["action_input"]
                        if isinstance(tool_input, dict):
                            tool_input = str(tool_input)
                        obs_str = str(obs or "")
                        obs_meta = extract_observation_meta(obs_str)

                        if tool_name == "CompileNavigator" and job.stage == "navigator":
                            job.publish("stage", {"stage": "navigator", "message": "CompileNavigator đang trích xuất hướng dẫn biên dịch..."})
                        elif tool_name in ("Shell", "ErrorSolver") and job.stage != "build":
                            job.stage = "build"
                            job.publish("stage", {"stage": "build", "message": "MasterAgent đang thực thi lệnh biên dịch trong Docker..."})

                        step_dict = {
                            "step": len(job.steps) + 1,
                            "thought": parsed["thought"],
                            "action": tool_name,
                            "action_input": str(tool_input),
                            "final_answer": "",
                            "is_final": False,
                            "observation": obs_str,
                            "exit_code": obs_meta["exit_code"],
                            "key_errors": obs_meta["key_errors"],
                            "badges": obs_meta["badges"],
                        }
                        job.steps.append(step_dict)
                        job.publish("step", step_dict)
                elif "output" in chunk:
                    final_ans = str(chunk.get("output", ""))
                    messages = chunk.get("messages", [])
                    msg_content = messages[0].content if messages else final_ans
                    res["final_answer"] = final_ans
                    res["output"] = msg_content or final_ans
                    final_step = {
                        "step": len(job.steps) + 1,
                        "thought": "",
                        "action": "Final Answer",
                        "action_input": "",
                        "final_answer": final_ans,
                        "is_final": True,
                        "observation": "",
                        "exit_code": None,
                        "key_errors": [],
                        "badges": [],
                    }
                    job.steps.append(final_step)
                    job.publish("step", final_step)

            # Layer 4 Verification
            job.stage = "verify"
            job.publish("stage", {"stage": "verify", "message": "Đang chạy bộ kiểm định độc lập 4 tầng (ELF, Magic Bytes, Target, file/ldd)..."})

            shell_call_count = len(shell.logger)
            artifacts_info = find_compiled_artifacts(
                local_path, job.target_files or None, shell=shell, ignore_relpaths=pre_existing
            )
            checker_non_strict = bool(
                is_compiled(local_path, job.target_files, strict=False, precomputed_found=artifacts_info)
            ) if job.target_files else bool(
                [a for a in artifacts_info["all_artifacts"] if not a.lower().endswith((".o", ".lo"))]
            )
            checker_strict = bool(
                is_compiled(local_path, job.target_files, strict=True, precomputed_found=artifacts_info)
            ) if job.target_files else checker_non_strict

            smoke_check = {"checked_count": 0, "passed": False, "missing_libs": [], "details": []}
            if artifacts_info["all_artifacts"]:
                smoke_check = smoke_check_artifact(
                    shell,
                    local_path,
                    job.target_files or None,
                    precomputed_found=artifacts_info,
                    ignore_relpaths=pre_existing,
                )

            # Parse model decision
            combined_verdict = cfg.strip_thinking_tags(res.get("final_answer") or res.get("output") or "")
            verdict_matches = re.findall(r"\bCOMPILATION[-_](SUCCESS|FAIL|UNCERTAIN)\b", combined_verdict, re.IGNORECASE)
            if verdict_matches:
                v = verdict_matches[-1].upper()
                model_ok = "True" if v == "SUCCESS" else ("UNCERTAIN" if v == "UNCERTAIN" else "False")
            else:
                model_ok = "UNCERTAIN" if "iteration limit or time limit" in combined_verdict.lower() else "False"

            elapsed_seconds = round(time.time() - (job.started_at or time.time()), 2)
            build_metadata = {
                "project": job.project_name,
                "model_result": model_ok,
                "checker_result": f"{checker_non_strict}(strict=False)",
                "ablation_mode": (
                    "baseline_no_nav_no_solver"
                    if (job.disable_navigator and job.disable_error_solver)
                    else ("no_navigator" if job.disable_navigator else ("no_error_solver" if job.disable_error_solver else "full"))
                ),
                "strict_checker": False,
                "checker_non_strict": checker_non_strict,
                "checker_strict": checker_strict,
                "elapsed_seconds": elapsed_seconds,
                "iterations": len(res["intermediate_steps"]),
                "tool_calls": {
                    "Shell": shell_call_count,
                    "CompileNavigator": len(nav.logger),
                    "ErrorSolver": len(solver.logger),
                },
                "matched_targets": artifacts_info["matched_targets"],
                "all_artifacts": artifacts_info["all_artifacts"][:50],
                "smoke_check": smoke_check,
            }

            # Persist standard log in outputs/runs/web_demo/
            try:
                save_logs(
                    self.log_dir,
                    job.project_name,
                    question,
                    tools,
                    res,
                    {
                        "Shell": list(shell.logger[:shell_call_count]),
                        "CompileNavigator": nav.logger,
                        "ErrorSolver": solver.logger,
                    },
                    local_path,
                    f"{checker_non_strict}(strict=False)",
                    model_ok,
                    build_metadata=build_metadata,
                    project_url=job.repo_url,
                )
            except Exception as log_err:
                logging.warning("[WebDemo] Failed to persist log for %s: %s", job.project_name, log_err)

            job.verification = enrich_verification(build_metadata, target_files=job.target_files)
            job.dockerfile = synthesize_dockerfile(job.project_name, job.repo_url, job.steps)
            job.stage = "done"
            job.status = "completed"
            job.finished_at = time.time()

            if not job.keep_container:
                job.cleanup_resources(remove_workspace=False)

            job.publish(
                "verification",
                {
                    "verification": job.verification,
                    "dockerfile": job.dockerfile,
                    "container_alive": bool(job.container_id and job._shell is not None),
                    "artifacts_available": bool(job.local_path and os.path.isdir(job.local_path)),
                },
            )
            job.publish("done", {"status": "completed", "elapsed_seconds": elapsed_seconds})

        except Exception as exc:
            logging.exception("[WebDemo] Job %s failed: %s", job.job_id, exc)
            job.error = str(exc)
            job.status = "failed"
            job.finished_at = time.time()
            job.cleanup_resources(remove_workspace=False)
            job.publish("error", {"error": str(exc)})
