"""
Log parser, artifact inspector, and Dockerfile synthesizer for NT521 CompileAgent Web Demo.

Converts raw `*.log.*.json` files (and live ReAct intermediate steps) into rich,
structured timeline events, 4-layer verification summaries, parsed `file`/`ldd`
binary metadata, and a reproducible Dockerfile from successful Shell commands.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


_EXIT_CODE_RE = re.compile(r"\[Exit code:\s*(-?\d+)\]", re.IGNORECASE)
_ACTION_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}Action\s*\d*\*{0,2}\s*:\s*([^\n]+)",
    re.IGNORECASE,
)
_ACTION_INPUT_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}Action\s*\d*\s*Input\s*\d*\*{0,2}\s*:\s*([\s\S]*)",
    re.IGNORECASE,
)
_FINAL_ANSWER_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}Final\s+Answer\*{0,2}\s*:\s*([\s\S]*)",
    re.IGNORECASE,
)
_KEY_ERROR_BLOCK_RE = re.compile(
    r"(\[Key Error Lines\][\s\S]*?)(?=\n\[(?:Tail|Exit code)|\Z)",
    re.IGNORECASE,
)

# Commands that only inspect state and should be omitted when synthesizing a Dockerfile
_READONLY_CMD_PREFIXES = (
    "ls",
    "ll",
    "tree",
    "pwd",
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "find",
    "grep",
    "rg",
    "file",
    "ldd",
    "nm",
    "readelf",
    "objdump",
    "stat",
    "which",
    "whereis",
    "whoami",
    "id",
    "uname",
    "env",
    "printenv",
    "echo",
    "ps",
    "df",
    "du",
    "free",
    "git status",
    "git log",
    "git branch",
)


def parse_react_response(raw_text: str) -> Dict[str, Any]:
    """Parse a raw ReAct LLM response into thought, action, action_input, final_answer."""
    text = str(raw_text or "").strip()
    if not text:
        return {
            "thought": "",
            "action": "",
            "action_input": "",
            "final_answer": "",
            "is_final": False,
        }

    fa_match = _FINAL_ANSWER_RE.search(text)
    act_match = _ACTION_RE.search(text)

    # Prefer Action if it appears before Final Answer (mirrors SafeReActSingleInputOutputParser)
    if act_match and (not fa_match or act_match.start() < fa_match.start()):
        thought = text[: act_match.start()].strip()
        thought = re.sub(r"^\s*\*{0,2}Thought\*{0,2}\s*:\s*", "", thought, flags=re.IGNORECASE).strip()
        action = act_match.group(1).strip().strip("`*")
        rest = text[act_match.end() :]
        inp_match = _ACTION_INPUT_RE.search(rest)
        action_input = inp_match.group(1).strip() if inp_match else ""
        # Strip trailing Observation if hallucinated
        action_input = re.split(r"\n\s*Observation\s*:", action_input, maxsplit=1)[0].strip()
        return {
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "final_answer": "",
            "is_final": False,
        }

    if fa_match:
        thought = text[: fa_match.start()].strip()
        thought = re.sub(r"^\s*\*{0,2}Thought\*{0,2}\s*:\s*", "", thought, flags=re.IGNORECASE).strip()
        final_answer = fa_match.group(1).strip()
        return {
            "thought": thought,
            "action": "Final Answer",
            "action_input": "",
            "final_answer": final_answer,
            "is_final": True,
        }

    return {
        "thought": text,
        "action": "",
        "action_input": "",
        "final_answer": "",
        "is_final": False,
    }


def extract_observation_meta(observation: str) -> Dict[str, Any]:
    """Extract exit code, key error lines, and stability guard badges from a tool observation."""
    obs = str(observation or "")
    exit_code: Optional[int] = None
    m_ec = _EXIT_CODE_RE.search(obs)
    if m_ec:
        try:
            exit_code = int(m_ec.group(1))
        except ValueError:
            exit_code = None

    key_errors: List[str] = []
    m_err = _KEY_ERROR_BLOCK_RE.search(obs)
    if m_err:
        for line in m_err.group(1).splitlines()[1:]:
            s = line.strip()
            if s:
                key_errors.append(s)

    low = obs.lower()
    badges: List[str] = []
    if "state-epoch" in low or "already ran" in low or "repeated" in low or "loop detected" in low:
        badges.append("anti-loop")
    if "truncated" in low or "compacted" in low or "omitted" in low:
        badges.append("compacted")
    if "blocked interactive" in low or "tui" in low or "non-interactive" in low:
        badges.append("pty-guard")
    if "stuck_timeout" in low or "timed out" in low:
        badges.append("timeout-recovery")

    return {
        "exit_code": exit_code,
        "key_errors": key_errors[:25],
        "badges": badges,
    }


def parse_file_output(file_output: str) -> Dict[str, Any]:
    """Parse `file -L` output into structured badges (format, arch, linkage, dwarf)."""
    raw = str(file_output or "").strip()
    desc = raw.split(":", 1)[1].strip() if ":" in raw else raw
    low = desc.lower()

    if "ar archive" in low:
        kind = "Static Archive (.a)"
    elif "shared object" in low or "pie executable" in low:
        kind = "Shared Library / PIE" if ".so" in raw else "PIE Executable"
    elif "executable" in low:
        kind = "ELF Executable"
    elif "relocatable" in low:
        kind = "Object File (.o)"
    elif "elf" in low:
        kind = "ELF Binary"
    else:
        kind = "Unknown"

    arch = "x86-64" if "x86-64" in low else (
        "ARM64" if ("aarch64" in low or "arm64" in low) else (
            "x86 (32-bit)" if "intel 80386" in low else ""
        )
    )
    bits = "64-bit" if "64-bit" in low else ("32-bit" if "32-bit" in low else "")
    linkage = (
        "dynamically linked"
        if "dynamically linked" in low
        else ("statically linked" if "statically linked" in low else "")
    )
    has_dwarf = ("with debug_info" in low) or ("not stripped" in low)
    is_stripped = (", stripped" in low) and ("not stripped" not in low)

    return {
        "raw": raw,
        "description": desc,
        "kind": kind,
        "arch": arch,
        "bits": bits,
        "linkage": linkage,
        "has_dwarf": has_dwarf,
        "is_stripped": is_stripped,
    }


def parse_ldd_output(ldd_output: str) -> List[Dict[str, Any]]:
    """Parse `ldd` output into a list of shared library dependency entries."""
    deps: List[Dict[str, Any]] = []
    for line in str(ldd_output or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if "not a dynamic executable" in s.lower() or "statically linked" in s.lower():
            continue
        if "=>" in s:
            name_part, right = s.split("=>", 1)
            name = name_part.strip()
            right = right.strip()
            missing = "not found" in right.lower()
            resolved_path = "" if missing else re.sub(r"\s*\(0x[0-9a-fA-F]+\)\s*$", "", right).strip()
            deps.append({
                "name": name,
                "path": resolved_path,
                "missing": missing,
                "raw": s,
            })
        else:
            # e.g. linux-vdso.so.1 (0x...) or /lib64/ld-linux-x86-64.so.2 (0x...)
            clean = re.sub(r"\s*\(0x[0-9a-fA-F]+\)\s*$", "", s).strip()
            if clean:
                deps.append({
                    "name": os.path.basename(clean),
                    "path": clean,
                    "missing": "not found" in s.lower(),
                    "raw": s,
                })
    return deps


def _classify_artifact_path(rel_path: str, matched_set: set) -> str:
    base = os.path.basename(rel_path)
    low = base.lower()
    if low.endswith(".a"):
        return "static_lib"
    if low.endswith(".so") or ".so." in low:
        return "shared_lib"
    if low.endswith((".o", ".lo")):
        return "object"
    return "executable"


def enrich_verification(build: Dict[str, Any], target_files: Optional[List[str]] = None) -> Dict[str, Any]:
    """Build a structured 4-layer verification summary + enriched binary list."""
    model_result = str(build.get("model_result", "False"))
    checker_non_strict = bool(build.get("checker_non_strict", False))
    checker_strict = bool(build.get("checker_strict", False))
    matched_targets = list(build.get("matched_targets") or [])
    all_artifacts = list(build.get("all_artifacts") or [])
    smoke = build.get("smoke_check") or {}
    smoke_details = list(smoke.get("details") or [])

    # Diagnosis (FP / FN detection)
    model_true = model_result == "True"
    if not target_files and not matched_targets and all_artifacts:
        # Auto-discovery mode (custom GitHub URL without target list)
        non_obj = [a for a in all_artifacts if not a.lower().endswith((".o", ".lo"))]
        if non_obj and smoke.get("passed"):
            diagnosis = "Success (Auto-Discovery)"
            diagnosis_type = "success"
        elif non_obj:
            diagnosis = "Artifacts Built (Smoke Check Warning)"
            diagnosis_type = "warning"
        else:
            diagnosis = "No Executable/Library Built"
            diagnosis_type = "fail"
    else:
        if model_true and checker_non_strict:
            diagnosis = "Success (Verified)"
            diagnosis_type = "success"
        elif model_true and not checker_non_strict:
            diagnosis = "False Positive Blocked (LLM=True, Checker=False)"
            diagnosis_type = "fp"
        elif not model_true and checker_non_strict:
            diagnosis = "False Negative Rescued (LLM!=True, Checker=True)"
            diagnosis_type = "fn"
        else:
            diagnosis = "Compilation Failed"
            diagnosis_type = "fail"

    details_by_art = {d.get("artifact"): d for d in smoke_details if isinstance(d, dict)}
    matched_set = set(matched_targets)
    combined_paths = list(dict.fromkeys(matched_targets + all_artifacts))

    artifacts_enriched: List[Dict[str, Any]] = []
    for rel in combined_paths:
        sm = details_by_art.get(rel)
        file_meta = parse_file_output(sm.get("file_output", "")) if sm else None
        ldd_deps = parse_ldd_output(sm.get("ldd_output", "")) if sm else []
        artifacts_enriched.append({
            "path": rel,
            "basename": os.path.basename(rel),
            "category": _classify_artifact_path(rel, matched_set),
            "is_target_match": rel in matched_set,
            "smoke_checked": sm is not None,
            "smoke_ok": bool(sm.get("ok")) if sm else None,
            "file_meta": file_meta,
            "ldd_deps": ldd_deps,
            "missing_lib": bool(sm.get("missing_lib")) if sm else False,
        })

    return {
        "model_result": model_result,
        "checker_non_strict": checker_non_strict,
        "checker_strict": checker_strict,
        "smoke_passed": bool(smoke.get("passed", False)),
        "smoke_checked_count": int(smoke.get("checked_count", 0) or 0),
        "missing_libs": list(smoke.get("missing_libs") or []),
        "diagnosis": diagnosis,
        "diagnosis_type": diagnosis_type,
        "matched_targets": matched_targets,
        "all_artifacts": all_artifacts,
        "target_files": list(target_files or []),
        "artifacts": artifacts_enriched,
        "elapsed_seconds": build.get("elapsed_seconds", 0),
        "iterations": build.get("iterations", 0),
        "tool_calls": build.get("tool_calls") or {},
        "ablation_mode": build.get("ablation_mode", "full"),
    }


def _is_readonly_command(cmd: str) -> bool:
    stripped = cmd.strip()
    if not stripped:
        return True
    cleaned = re.sub(r"\b\d*>\s*/dev/null\b", "", stripped)
    first_token = cleaned.split()[0].lower() if cleaned.split() else ""
    if cleaned.lower().startswith(_READONLY_CMD_PREFIXES) or first_token in _READONLY_CMD_PREFIXES:
        if not any(op in cleaned for op in ("&&", ";", " > ", " >> ")):
            return True
    if any(op in cleaned for op in (" > ", " >> ", "apt-get", "apt ", "cmake", "make", "ninja", "meson", "configure", "autogen", "gcc", "g++", "clang", "patch", "sed -i", "mkdir", "cp ", "mv ", "rm ", "chmod", "ldconfig", "wget", "curl", "tar ", "git ")):
        if cleaned.startswith(("git status", "git log", "git branch", "git diff")):
            return True
        return False
    if cleaned.lower().startswith(_READONLY_CMD_PREFIXES) or first_token in _READONLY_CMD_PREFIXES:
        return True
    return False


def synthesize_dockerfile(
    project_name: str,
    repo_url: str,
    steps: List[Dict[str, Any]],
) -> str:
    """
    Generate a reproducible Dockerfile from successful state-mutating Shell commands
    recorded during a build (aligning with Slide 27 Future Work).
    """
    build_cmds: List[str] = []
    for step in steps:
        if step.get("action") != "Shell":
            continue
        cmd = str(step.get("action_input") or "").strip()
        ec = step.get("exit_code")
        # Include commands that succeeded (exit_code == 0 or unknown when no error)
        if not cmd:
            continue
        if ec is not None and ec != 0:
            continue
        if _is_readonly_command(cmd):
            continue
        # Avoid exact consecutive duplicates
        if build_cmds and build_cmds[-1] == cmd:
            continue
        build_cmds.append(cmd)

    lines = [
        f"# Auto-generated reproducible build Dockerfile for {project_name}",
        "# Generated by NT521_CompileAgent Web Demo",
        "FROM autocompiler:gcc13",
        "",
        "WORKDIR /work",
    ]
    if repo_url:
        lines.append(f"RUN git clone --depth 1 {repo_url} /work")
    else:
        lines.append("# COPY . /work")
    lines.append("")

    if not build_cmds:
        lines.append("# No successful build commands were captured in this run.")
    else:
        lines.append("# Reconstructed build sequence (filtered from successful Shell steps):")
        for cmd in build_cmds:
            # Handle multi-line commands cleanly
            safe_cmd = cmd.replace("\r\n", "\n").strip()
            if "\n" in safe_cmd:
                joined = " && \\\n    ".join(c.strip() for c in safe_cmd.splitlines() if c.strip())
                lines.append(f"RUN {joined}")
            else:
                lines.append(f"RUN {safe_cmd}")

    lines.append("")
    return "\n".join(lines)


def parse_log_file(json_path: str, projects_map: Optional[Dict[str, dict]] = None) -> Dict[str, Any]:
    """Parse a saved `*.log.*.json` file into the full Web Demo session payload."""
    with open(json_path, "r", encoding="utf-8", errors="replace") as f:
        raw = json.load(f)

    build = raw.get("build") or {}
    proj_name = str(build.get("project") or os.path.basename(json_path).split(".log.")[0])
    proj_info = (projects_map or {}).get(proj_name.lower(), {})
    repo_url = proj_info.get("url", "")
    target_files = proj_info.get("files", [])

    auto = raw.get("autocompiler") or []
    steps: List[Dict[str, Any]] = []

    # auto structure from assemble_all_to_json:
    # auto[0] = [init_prompt, model_resp_0]
    # auto[i] = [observation_{i-1}, model_resp_i]
    # last entry has final model output
    for idx in range(len(auto)):
        pair = auto[idx]
        if not isinstance(pair, list) or len(pair) < 2:
            continue
        model_resp = str(pair[1] or "")
        parsed = parse_react_response(model_resp)
        observation = ""
        if idx + 1 < len(auto) and isinstance(auto[idx + 1], list) and auto[idx + 1]:
            observation = str(auto[idx + 1][0] or "")

        obs_meta = extract_observation_meta(observation)
        step_entry = {
            "step": idx + 1,
            "thought": parsed["thought"],
            "action": parsed["action"] or ("Final Answer" if idx == len(auto) - 1 else "Unknown"),
            "action_input": parsed["action_input"],
            "final_answer": parsed["final_answer"],
            "is_final": parsed["is_final"] or (idx == len(auto) - 1 and not parsed["action"]),
            "observation": observation,
            "exit_code": obs_meta["exit_code"],
            "key_errors": obs_meta["key_errors"],
            "badges": obs_meta["badges"],
        }
        steps.append(step_entry)

    verification = enrich_verification(build, target_files=target_files)
    dockerfile = synthesize_dockerfile(proj_name, repo_url, steps)

    return {
        "project": proj_name,
        "repo_url": repo_url,
        "log_file": os.path.basename(json_path),
        "steps": steps,
        "verification": verification,
        "dockerfile": dockerfile,
        "tools_summary": {
            "Shell": len((raw.get("tools") or {}).get("Shell") or []),
            "CompileNavigator": len((raw.get("tools") or {}).get("CompileNavigator") or []),
            "ErrorSolver": len((raw.get("tools") or {}).get("ErrorSolver") or []),
        },
    }


def list_replay_logs(runs_dir: str, projects_map: Optional[Dict[str, dict]] = None) -> List[Dict[str, Any]]:
    """Index available replayable runs across subdirectories in `outputs/runs/`."""
    items: List[Dict[str, Any]] = []
    if not runs_dir or not os.path.isdir(runs_dir):
        return items

    for run_name in sorted(os.listdir(runs_dir)):
        run_path = os.path.join(runs_dir, run_name)
        if not os.path.isdir(run_path):
            continue

        # Keep latest log per project in each run folder
        latest_by_proj: Dict[str, Tuple[str, dict]] = {}
        for fp in sorted(glob.glob(os.path.join(run_path, "*.log.*.json"))):
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    data = json.load(f)
                build = data.get("build") if isinstance(data, dict) else None
                if not isinstance(build, dict):
                    continue
                proj = str(build.get("project") or os.path.basename(fp).split(".log.")[0])
                latest_by_proj[proj] = (fp, build)
            except Exception:
                continue

        for proj, (fp, build) in sorted(latest_by_proj.items(), key=lambda kv: kv[0].lower()):
            proj_info = (projects_map or {}).get(proj.lower(), {})
            smoke = build.get("smoke_check") or {}
            items.append({
                "id": f"{run_name}/{os.path.basename(fp)}",
                "run": run_name,
                "project": proj,
                "repo_url": proj_info.get("url", ""),
                "checker_non_strict": bool(build.get("checker_non_strict", False)),
                "checker_strict": bool(build.get("checker_strict", False)),
                "smoke_passed": bool(smoke.get("passed", False)),
                "model_result": str(build.get("model_result", "False")),
                "iterations": int(build.get("iterations", 0) or 0),
                "elapsed_seconds": float(build.get("elapsed_seconds", 0) or 0),
                "tool_calls": build.get("tool_calls") or {},
                "ablation_mode": build.get("ablation_mode", "full"),
                "matched_count": len(build.get("matched_targets") or []),
                "artifact_count": len(build.get("all_artifacts") or []),
            })
    return items
