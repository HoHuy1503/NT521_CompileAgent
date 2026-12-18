/* NT521 CompileAgent Interactive Web Demo Frontend */
(() => {
  const state = {
    mode: "live", // "live" | "replay"
    benchmarkProjects: [],
    replayItems: [],
    replayTimer: null,
    replayPlaying: false,
    currentJobId: null,
    currentEventSource: null,
    liveTimer: null,
    liveStartTs: null,
    currentDockerfile: "",
    currentProjectName: "project",
    containerAlive: false,
    artifactsAvailable: false,
    quickRunArtifact: "",
    toolCounts: { Shell: 0, CompileNavigator: 0, ErrorSolver: 0 },
    stepsCount: 0,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* ==================== HEALTH CHECK ==================== */
  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const dEl = $("health-docker");
      const lEl = $("health-llm");

      if (data.docker?.daemon_ok && data.docker?.image_ok) {
        dEl.innerHTML = `<span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span><span class="text-emerald-300 font-medium">Docker: gcc13 OK</span>`;
      } else if (data.docker?.daemon_ok) {
        dEl.innerHTML = `<span class="w-2.5 h-2.5 rounded-full bg-amber-400"></span><span class="text-amber-300 font-medium">Docker: thiếu image gcc13</span>`;
      } else {
        dEl.innerHTML = `<span class="w-2.5 h-2.5 rounded-full bg-rose-400"></span><span class="text-rose-300 font-medium">Docker offline</span>`;
      }

      if (data.llm?.online) {
        lEl.innerHTML = `<span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span><span class="text-emerald-300 font-medium">LLM: ${escapeHtml(data.llm.model)}</span>`;
      } else {
        lEl.innerHTML = `<span class="w-2.5 h-2.5 rounded-full bg-amber-400"></span><span class="text-amber-300 font-medium" title="${escapeHtml(data.llm?.base_url || "")}">LLM offline (dùng Replay OK)</span>`;
      }
    } catch {
      // ignore
    }
  }

  /* ==================== MODE SWITCHING ==================== */
  function setMode(mode) {
    state.mode = mode;
    const isLive = mode === "live";
    $("panel-live").classList.toggle("hidden", !isLive);
    $("panel-replay").classList.toggle("hidden", isLive);

    $("tab-live").className = isLive
      ? "px-4 py-2 rounded-md text-sm font-semibold transition bg-sky-500/20 text-sky-300 border border-sky-500/30"
      : "px-4 py-2 rounded-md text-sm font-semibold transition text-slate-400 hover:text-slate-200 border border-transparent";

    $("tab-replay").className = !isLive
      ? "px-4 py-2 rounded-md text-sm font-semibold transition bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
      : "px-4 py-2 rounded-md text-sm font-semibold transition text-slate-400 hover:text-slate-200 border border-transparent";
  }

  function setVerifySubtab(tab) {
    const isVerify = tab === "verify";
    $("view-verify").classList.toggle("hidden", !isVerify);
    $("view-dockerfile").classList.toggle("hidden", isVerify);
    $("subtab-verify").className = isVerify
      ? "px-3 py-1.5 rounded bg-slate-800 text-slate-100 font-semibold"
      : "px-3 py-1.5 rounded text-slate-400 hover:text-slate-200 font-medium";
    $("subtab-dockerfile").className = !isVerify
      ? "px-3 py-1.5 rounded bg-slate-800 text-slate-100 font-semibold"
      : "px-3 py-1.5 rounded text-slate-400 hover:text-slate-200 font-medium";
  }

  /* ==================== PIPELINE STEPPER ==================== */
  const STAGE_ORDER = ["clone", "navigator", "build", "verify", "done"];

  function updateStage(currentStage, failed = false) {
    const idx = STAGE_ORDER.indexOf(currentStage);
    const ids = ["clone", "navigator", "build", "verify"];
    ids.forEach((st, i) => {
      const box = $(`stage-${st}`);
      const icon = box.querySelector(".stage-icon");
      box.classList.remove(
        "border-sky-500/60", "bg-sky-500/10",
        "border-emerald-500/50", "bg-emerald-500/10",
        "border-rose-500/50", "bg-rose-500/10"
      );
      icon.classList.remove("bg-sky-500", "bg-emerald-500", "bg-rose-500", "text-slate-950", "pulse-dot");

      if (failed && i === Math.max(0, Math.min(idx, 3))) {
        box.classList.add("border-rose-500/50", "bg-rose-500/10");
        icon.classList.add("bg-rose-500", "text-slate-950");
        icon.textContent = "!";
      } else if (idx > i || currentStage === "done") {
        box.classList.add("border-emerald-500/50", "bg-emerald-500/10");
        icon.classList.add("bg-emerald-500", "text-slate-950");
        icon.textContent = String(i + 1);
      } else if (idx === i) {
        box.classList.add("border-sky-500/60", "bg-sky-500/10");
        icon.classList.add("bg-sky-500", "text-slate-950", "pulse-dot");
        icon.textContent = String(i + 1);
      } else {
        icon.textContent = String(i + 1);
      }
    });
  }

  function resetWorkspace(title, badgeText = "", badgeClass = "") {
    state.toolCounts = { Shell: 0, CompileNavigator: 0, ErrorSolver: 0 };
    state.stepsCount = 0;
    state.currentDockerfile = "";
    state.containerAlive = false;
    state.artifactsAvailable = false;

    $("session-title").textContent = title;
    const sb = $("session-badge");
    if (badgeText) {
      sb.textContent = badgeText;
      sb.className = `px-2.5 py-0.5 text-xs font-semibold rounded-full ${badgeClass}`;
      sb.classList.remove("hidden");
    } else {
      sb.classList.add("hidden");
    }

    $("metric-time").textContent = "0.0s";
    $("metric-steps").textContent = "0";
    $("metric-shell").textContent = "0";
    $("metric-nav").textContent = "0";
    $("metric-solver").textContent = "0";

    $("timeline-container").innerHTML = "";
    $("verify-empty").classList.remove("hidden");
    $("verify-content").classList.add("hidden");
    $("dockerfile-code").textContent = "# Đang tổng hợp Dockerfile sau khi hoàn tất build...";
    updateStage("init");
  }

  /* ==================== TIMELINE RENDERING ==================== */
  function renderStepCard(step) {
    state.stepsCount += 1;
    $("metric-steps").textContent = String(state.stepsCount);

    const action = step.action || "Step";
    if (action === "Shell") state.toolCounts.Shell += 1;
    else if (action === "CompileNavigator") state.toolCounts.CompileNavigator += 1;
    else if (action === "ErrorSolver") state.toolCounts.ErrorSolver += 1;

    $("metric-shell").textContent = String(state.toolCounts.Shell);
    $("metric-nav").textContent = String(state.toolCounts.CompileNavigator);
    $("metric-solver").textContent = String(state.toolCounts.ErrorSolver);

    const palette = {
      Shell: { badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30", dot: "bg-emerald-400", label: "Shell PTY" },
      CompileNavigator: { badge: "bg-sky-500/15 text-sky-300 border-sky-500/30", dot: "bg-sky-400", label: "CompileNavigator" },
      ErrorSolver: { badge: "bg-amber-500/15 text-amber-300 border-amber-500/30", dot: "bg-amber-400", label: "ErrorSolver (3-Agent Debate)" },
      "Final Answer": { badge: "bg-violet-500/15 text-violet-300 border-violet-500/30", dot: "bg-violet-400", label: "Final Decision" },
    }[action] || { badge: "bg-slate-700/60 text-slate-200 border-slate-600", dot: "bg-slate-400", label: escapeHtml(action) };

    let exitBadge = "";
    if (step.exit_code !== null && step.exit_code !== undefined) {
      const ok = Number(step.exit_code) === 0;
      exitBadge = ok
        ? `<span class="px-2.5 py-0.5 rounded text-xs font-mono font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Exit 0</span>`
        : `<span class="px-2.5 py-0.5 rounded text-xs font-mono font-semibold bg-rose-500/15 text-rose-300 border border-rose-500/30">Exit ${escapeHtml(step.exit_code)}</span>`;
    }

    const guardMap = {
      "anti-loop": `<span class="px-2 py-0.5 rounded text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30">State-Epoch Anti-Loop</span>`,
      compacted: `<span class="px-2 py-0.5 rounded text-xs font-medium bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">Context Compacted</span>`,
      "pty-guard": `<span class="px-2 py-0.5 rounded text-xs font-medium bg-rose-500/15 text-rose-300 border border-rose-500/30">PTY Guard</span>`,
      "timeout-recovery": `<span class="px-2 py-0.5 rounded text-xs font-medium bg-orange-500/15 text-orange-300 border border-orange-500/30">Timeout Guard</span>`,
    };
    const guardBadges = (step.badges || []).map((b) => guardMap[b] || "").join("");

    const thoughtHtml = step.thought
      ? `<div class="text-sm text-slate-200 leading-relaxed bg-slate-900/70 border border-slate-800/80 rounded-lg p-3">
           <span class="text-xs uppercase tracking-wider text-slate-400 font-semibold block mb-1">Thought (Local LLM)</span>
           ${escapeHtml(step.thought)}
         </div>`
      : "";

    const cmdHtml = step.action_input
      ? `<div class="terminal-block px-3.5 py-2.5 text-sky-300 overflow-x-auto">
           <span class="text-slate-500 select-none mr-2">${action === "Shell" ? "$" : ">"}</span><span>${escapeHtml(step.action_input)}</span>
         </div>`
      : "";

    const finalHtml = step.final_answer
      ? `<div class="rounded-lg p-3.5 bg-violet-500/10 border border-violet-500/30 text-sm text-violet-100 font-mono whitespace-pre-wrap">${escapeHtml(step.final_answer)}</div>`
      : "";

    const keyErrHtml =
      step.key_errors && step.key_errors.length
        ? `<div class="rounded-lg p-3 bg-rose-950/50 border border-rose-500/30 text-sm font-mono text-rose-200 overflow-x-auto">
             <div class="text-xs uppercase tracking-wider text-rose-400 font-semibold mb-1">Key Error Lines</div>
             ${escapeHtml(step.key_errors.slice(0, 8).join("\n"))}
           </div>`
        : "";

    const obsStr = step.observation || "";
    const obsPreview = obsStr.length > 1800 ? obsStr.slice(0, 1800) + `\n... [${obsStr.length - 1800} ký tự đã ẩn]` : obsStr;
    const obsHtml = obsStr
      ? `<details class="step-obs group" ${step.exit_code && step.exit_code !== 0 ? "open" : ""}>
           <summary class="cursor-pointer text-sm text-slate-400 hover:text-slate-200 select-none font-medium">
             Observation (${obsStr.length.toLocaleString()} ký tự)
           </summary>
           <pre class="terminal-block mt-2 p-3 text-slate-300 max-h-64 overflow-auto whitespace-pre-wrap">${escapeHtml(obsPreview)}</pre>
         </details>`
      : "";

    const card = document.createElement("div");
    card.className = "step-card step-connector pl-11 relative";
    card.innerHTML = `
      <div class="absolute left-1.5 top-3.5 w-6 h-6 rounded-full ${palette.dot} ring-4 ring-slate-950 flex items-center justify-center text-xs font-bold text-slate-950">${step.step}</div>
      <div class="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3 hover:border-slate-700/90 transition">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-wrap items-center gap-2">
            <span class="px-2.5 py-0.5 rounded-md text-xs font-semibold border ${palette.badge}">${palette.label}</span>
            ${exitBadge}
            ${guardBadges}
          </div>
          <span class="text-xs font-mono text-slate-400">Iter #${step.step}</span>
        </div>
        ${thoughtHtml}
        ${cmdHtml}
        ${finalHtml}
        ${keyErrHtml}
        ${obsHtml}
      </div>
    `;

    const container = $("timeline-container");
    container.appendChild(card);
    container.scrollTop = container.scrollHeight;
  }

  /* ==================== 4-LAYER VERIFICATION & BINARY INSPECTOR ==================== */
  function renderVerification(ver, dockerfile = "") {
    if (!ver) return;
    $("verify-empty").classList.add("hidden");
    $("verify-content").classList.remove("hidden");

    const diagStyles = {
      success: { cls: "bg-emerald-500/10 border-emerald-500/40 text-emerald-200", pillCls: "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40", pillText: "PASS" },
      fn: { cls: "bg-sky-500/10 border-sky-500/40 text-sky-200", pillCls: "bg-sky-500/20 text-sky-300 border border-sky-500/40", pillText: "FN RESCUED" },
      fp: { cls: "bg-amber-500/10 border-amber-500/40 text-amber-200", pillCls: "bg-amber-500/20 text-amber-300 border border-amber-500/40", pillText: "FP BLOCKED" },
      warning: { cls: "bg-amber-500/10 border-amber-500/40 text-amber-200", pillCls: "bg-amber-500/20 text-amber-300 border border-amber-500/40", pillText: "WARNING" },
      fail: { cls: "bg-rose-500/10 border-rose-500/40 text-rose-200", pillCls: "bg-rose-500/20 text-rose-300 border border-rose-500/40", pillText: "FAIL" },
    }[ver.diagnosis_type] || { cls: "bg-slate-800 border-slate-700 text-slate-200", pillCls: "bg-slate-700 text-slate-200", pillText: "INFO" };

    const banner = $("diagnosis-banner");
    banner.className = `rounded-lg p-4 border flex items-center justify-between gap-3 ${diagStyles.cls}`;
    $("diagnosis-text").textContent = ver.diagnosis || "—";
    const pill = $("diagnosis-status-pill");
    pill.className = `px-3 py-1 rounded-md text-xs font-mono font-bold uppercase tracking-wider shrink-0 ${diagStyles.pillCls}`;
    pill.textContent = diagStyles.pillText;

    // 3-Way Comparison
    const mr = ver.model_result;
    $("cmp-model").innerHTML =
      mr === "True"
        ? `<span class="text-emerald-300">True</span>`
        : mr === "UNCERTAIN"
        ? `<span class="text-amber-300">UNCERTAIN</span>`
        : `<span class="text-rose-300">False</span>`;

    $("cmp-checker").innerHTML =
      `<span class="${ver.checker_non_strict ? "text-emerald-300" : "text-rose-300"}">${ver.checker_non_strict ? "PASS" : "FAIL"}</span>` +
      ` <span class="text-slate-500">/</span> ` +
      `<span class="${ver.checker_strict ? "text-emerald-300" : "text-slate-400"}">${ver.checker_strict ? "Strict" : "Partial"}</span>`;

    $("cmp-smoke").innerHTML = ver.smoke_passed
      ? `<span class="text-emerald-300">PASS (${ver.smoke_checked_count})</span>`
      : `<span class="text-rose-300">FAIL (${ver.smoke_checked_count})</span>`;

    // 4-Layer Breakdown
    $("layer1-val").textContent = "Đã lọc binary có sẵn";
    $("layer2-val").textContent = `${(ver.all_artifacts || []).length} ELF/Archive hợp lệ`;
    if (ver.target_files && ver.target_files.length) {
      $("layer3-val").textContent = `${(ver.matched_targets || []).length} khớp / ${ver.target_files.length} target`;
    } else {
      $("layer3-val").textContent = "Auto-Discovery Mode";
    }
    $("layer4-val").textContent = ver.smoke_passed
      ? `Đạt file -L & ldd (0 thiếu lib)`
      : ver.missing_libs && ver.missing_libs.length
      ? `Thiếu ${ver.missing_libs.length} shared lib`
      : "Chưa đạt Smoke Check";

    // Artifacts List
    const list = $("artifacts-list");
    list.innerHTML = "";
    const artifacts = ver.artifacts || [];
    $("artifact-count-badge").textContent = `${artifacts.length} files`;

    if (!artifacts.length) {
      list.innerHTML = `<div class="text-sm text-slate-400 italic py-4 text-center">Không phát hiện tệp ELF hoặc thư viện .so/.a mới nào trong /work.</div>`;
    } else {
      artifacts.forEach((art) => {
        const catBadge = {
          executable: `<span class="px-2 py-0.5 rounded text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">ELF Exec</span>`,
          shared_lib: `<span class="px-2 py-0.5 rounded text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">Shared .so</span>`,
          static_lib: `<span class="px-2 py-0.5 rounded text-xs font-semibold bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">Static .a</span>`,
          object: `<span class="px-2 py-0.5 rounded text-xs font-semibold bg-slate-700 text-slate-300">Object .o</span>`,
        }[art.category] || "";

        const targetTag = art.is_target_match
          ? `<span class="px-2 py-0.5 rounded text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30">Target Match</span>`
          : "";

        let metaBadges = "";
        if (art.file_meta) {
          const fm = art.file_meta;
          if (fm.arch) metaBadges += `<span class="px-2 py-0.5 rounded text-xs bg-slate-800 text-slate-200 font-mono">${escapeHtml(fm.arch)}</span>`;
          if (fm.linkage) metaBadges += `<span class="px-2 py-0.5 rounded text-xs bg-slate-800 text-slate-200">${escapeHtml(fm.linkage)}</span>`;
          if (fm.has_dwarf) {
            metaBadges += `<span class="px-2 py-0.5 rounded text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">DWARF Kept</span>`;
          }
        }

        let lddHtml = "";
        if (art.ldd_deps && art.ldd_deps.length) {
          const rows = art.ldd_deps
            .map(
              (d) => `<div class="flex items-center justify-between gap-2 text-xs font-mono py-1">
                <span class="${d.missing ? "text-rose-300" : "text-slate-200"} truncate">${escapeHtml(d.name)}</span>
                <span class="${d.missing ? "text-rose-400 font-semibold" : "text-emerald-400 font-medium"} shrink-0">${d.missing ? "NOT FOUND" : "OK"}</span>
              </div>`
            )
            .join("");
          lddHtml = `<details class="mt-2.5">
            <summary class="cursor-pointer text-xs text-slate-300 hover:text-slate-100 font-medium">
              Thư viện liên kết động <code>ldd</code> (${art.ldd_deps.length})
            </summary>
            <div class="mt-2 pl-3 border-l border-slate-700 space-y-0.5">${rows}</div>
          </details>`;
        }

        const actionsHtml = [];
        if (state.mode === "live" && state.currentJobId && state.containerAlive && art.category === "executable") {
          actionsHtml.push(
            `<button class="btn-quickrun px-2.5 py-1 rounded bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 text-xs font-semibold transition" data-art="${escapeHtml(art.path)}">Quick Run</button>`
          );
        }
        if (state.mode === "live" && state.currentJobId && state.artifactsAvailable) {
          actionsHtml.push(
            `<a href="/api/jobs/${encodeURIComponent(state.currentJobId)}/artifact?path=${encodeURIComponent(art.path)}" class="px-2.5 py-1 rounded bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/30 text-xs font-semibold transition">Tải</a>`
          );
        }

        const el = document.createElement("div");
        el.className = "rounded-lg border border-slate-800 bg-slate-900/70 p-3.5 space-y-2";
        el.innerHTML = `
          <div class="flex items-start justify-between gap-2">
            <div class="min-w-0">
              <div class="font-mono text-sm font-semibold text-slate-100 truncate" title="${escapeHtml(art.path)}">${escapeHtml(art.path)}</div>
              <div class="flex flex-wrap items-center gap-1.5 mt-1.5">${catBadge}${targetTag}${metaBadges}</div>
            </div>
            <div class="flex items-center gap-1.5 shrink-0">${actionsHtml.join("")}</div>
          </div>
          ${lddHtml}
        `;
        list.appendChild(el);
      });

      list.querySelectorAll(".btn-quickrun").forEach((btn) => {
        btn.addEventListener("click", () => openQuickRunModal(btn.dataset.art));
      });
    }

    // Dockerfile
    if (dockerfile) {
      state.currentDockerfile = dockerfile;
      $("dockerfile-code").textContent = dockerfile;
    }
  }

  /* ==================== LIVE BUILD (SSE) ==================== */
  async function loadBenchmarkProjects() {
    try {
      const res = await fetch("/api/benchmark/projects");
      const data = await res.json();
      state.benchmarkProjects = data.projects || [];
    } catch {
      state.benchmarkProjects = [];
    }
  }

  function autoDetectBenchmarkTargets(url) {
    const norm = (url || "").trim().replace(/\/+$/, "").replace(/\.git$/i, "").toLowerCase();
    const match = state.benchmarkProjects.find(
      (p) => (p.url || "").trim().replace(/\/+$/, "").replace(/\.git$/i, "").toLowerCase() === norm
    );
    if (match) {
      $("input-targets").value = (match.files || []).join(", ");
      $("target-mode-hint").textContent = `(tự động khớp CompileAgentBench: ${match.name})`;
    } else {
      $("target-mode-hint").textContent = "(để trống = Auto-Discovery ELF)";
    }
  }

  function stopLiveTimersAndStream() {
    if (state.currentEventSource) {
      state.currentEventSource.close();
      state.currentEventSource = null;
    }
    if (state.liveTimer) {
      clearInterval(state.liveTimer);
      state.liveTimer = null;
    }
    $("live-indicator").classList.add("hidden");
    $("btn-start-build").disabled = false;
    $("btn-cancel-build").classList.add("hidden");
  }

  async function startLiveBuild(e) {
    e.preventDefault();
    stopReplay();
    stopLiveTimersAndStream();

    const repoUrl = $("input-repo-url").value.trim();
    const targetsRaw = $("input-targets").value.trim();
    const targetFiles = targetsRaw ? targetsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];

    const payload = {
      repo_url: repoUrl,
      target_files: targetFiles,
      disable_navigator: !$("opt-navigator").checked,
      disable_error_solver: !$("opt-solver").checked,
      keep_container: $("opt-keep-container").checked,
    };

    $("btn-start-build").disabled = true;
    try {
      const res = await fetch("/api/build", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const job = await res.json();
      state.currentJobId = job.job_id;
      state.currentProjectName = job.project;
      state.liveStartTs = Date.now();

      resetWorkspace(
        `${job.project} — Live Build`,
        "ĐANG CHẠY",
        "bg-sky-500/20 text-sky-300 border border-sky-500/30"
      );
      $("live-indicator").classList.remove("hidden");
      $("btn-cancel-build").classList.remove("hidden");
      updateStage("clone");

      state.liveTimer = setInterval(() => {
        const sec = ((Date.now() - state.liveStartTs) / 1000).toFixed(1);
        $("metric-time").textContent = `${sec}s`;
      }, 200);

      const es = new EventSource(`/api/jobs/${encodeURIComponent(job.job_id)}/stream`);
      state.currentEventSource = es;
      let renderedCount = 0;

      es.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot") {
          const snap = msg.data;
          updateStage(snap.stage || "clone", snap.status === "failed");
          (snap.steps || []).slice(renderedCount).forEach((s) => {
            renderStepCard(s);
            renderedCount += 1;
          });
          if (snap.verification) {
            state.containerAlive = !!snap.container_alive;
            state.artifactsAvailable = !!snap.artifacts_available;
            renderVerification(snap.verification, snap.dockerfile);
          }
        } else if (msg.type === "stage") {
          updateStage(msg.data.stage || "build");
        } else if (msg.type === "step") {
          renderStepCard(msg.data);
          renderedCount += 1;
        } else if (msg.type === "verification") {
          state.containerAlive = !!msg.data.container_alive;
          state.artifactsAvailable = !!msg.data.artifacts_available;
          renderVerification(msg.data.verification, msg.data.dockerfile);
        } else if (msg.type === "done") {
          updateStage("done");
          $("session-badge").textContent = "HOÀN TẤT";
          $("session-badge").className = "px-2.5 py-0.5 text-xs font-semibold rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30";
          $("metric-time").textContent = `${Number(msg.data.elapsed_seconds || 0).toFixed(1)}s`;
          stopLiveTimersAndStream();
        } else if (msg.type === "error") {
          updateStage("build", true);
          $("session-badge").textContent = "LỖI";
          $("session-badge").className = "px-2.5 py-0.5 text-xs font-semibold rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/30";
          const errBox = document.createElement("div");
          errBox.className = "rounded-lg p-3.5 bg-rose-950/60 border border-rose-500/40 text-sm text-rose-200 font-mono";
          errBox.textContent = `Lỗi thực thi: ${msg.data.error}`;
          $("timeline-container").appendChild(errBox);
          stopLiveTimersAndStream();
        }
      };

      es.onerror = () => {
        stopLiveTimersAndStream();
      };
    } catch (err) {
      alert(`Không thể bắt đầu build: ${err.message}`);
      stopLiveTimersAndStream();
    }
  }

  async function cancelLiveBuild() {
    if (!state.currentJobId) return;
    await fetch(`/api/jobs/${encodeURIComponent(state.currentJobId)}/cancel`, { method: "POST" });
    $("session-badge").textContent = "ĐÃ DỪNG";
    $("session-badge").className = "px-2.5 py-0.5 text-xs font-semibold rounded-full bg-slate-700 text-slate-300";
    stopLiveTimersAndStream();
  }

  /* ==================== REPLAY MODE ==================== */
  async function loadReplayList() {
    try {
      const res = await fetch("/api/replay/list");
      const data = await res.json();
      state.replayItems = data.items || [];
      const runs = data.runs || [];

      const runSel = $("replay-run-select");
      runSel.innerHTML = "";
      runs.forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r;
        opt.textContent = r;
        if (r === "benchmark_100") opt.selected = true;
        runSel.appendChild(opt);
      });
      populateReplayProjects();
    } catch {
      // ignore
    }
  }

  function populateReplayProjects() {
    const selectedRun = $("replay-run-select").value;
    const filtered = state.replayItems.filter((it) => it.run === selectedRun);
    $("replay-count").textContent = String(filtered.length);

    const projSel = $("replay-project-select");
    projSel.innerHTML = "";
    filtered.forEach((it) => {
      const statusText = it.checker_non_strict ? "[PASS]" : "[FAIL]";
      const opt = document.createElement("option");
      opt.value = it.id;
      opt.textContent = `${statusText} ${it.project} (${it.iterations} steps, ${Math.round(it.elapsed_seconds)}s)`;
      projSel.appendChild(opt);
    });
  }

  function stopReplay() {
    if (state.replayTimer) {
      clearTimeout(state.replayTimer);
      state.replayTimer = null;
    }
    state.replayPlaying = false;
    $("btn-replay-stop").classList.add("hidden");
  }

  async function startReplay(logIdOverride = null) {
    stopReplay();
    stopLiveTimersAndStream();

    const logId = logIdOverride || $("replay-project-select").value;
    if (!logId) return;

    const [runName, fname] = logId.split("/");
    const res = await fetch(`/api/replay/${encodeURIComponent(runName)}/${encodeURIComponent(fname)}`);
    if (!res.ok) {
      alert("Không đọc được file log replay.");
      return;
    }
    const data = await res.json();
    state.currentProjectName = data.project;

    resetWorkspace(
      `${data.project} — Replay (${runName})`,
      "REPLAY",
      "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
    );
    $("metric-time").textContent = `${Number(data.verification?.elapsed_seconds || 0).toFixed(1)}s`;

    const delayMs = Number($("replay-speed").value);
    const steps = data.steps || [];

    if (delayMs === 0) {
      steps.forEach((s) => renderStepCard(s));
      updateStage("done");
      renderVerification(data.verification, data.dockerfile);
      return;
    }

    state.replayPlaying = true;
    $("btn-replay-stop").classList.remove("hidden");
    updateStage("clone");

    let idx = 0;
    const tick = () => {
      if (!state.replayPlaying) return;
      if (idx < steps.length) {
        const s = steps[idx];
        if (s.action === "CompileNavigator") updateStage("navigator");
        else if (s.action === "Shell" || s.action === "ErrorSolver") updateStage("build");
        renderStepCard(s);
        idx += 1;
        state.replayTimer = setTimeout(tick, delayMs);
      } else {
        updateStage("verify");
        state.replayTimer = setTimeout(() => {
          updateStage("done");
          renderVerification(data.verification, data.dockerfile);
          stopReplay();
        }, Math.min(delayMs, 350));
      }
    };
    state.replayTimer = setTimeout(tick, 120);
  }

  /* ==================== QUICK RUN MODAL ==================== */
  function openQuickRunModal(relPath) {
    state.quickRunArtifact = relPath;
    $("qr-artifact-label").textContent = `/work/${relPath}`;
    $("qr-args").value = "--help";
    $("qr-output").textContent = 'Nhấn "Chạy lệnh" để thực thi tệp nhị phân bên trong container Docker...';
    $("quickrun-modal").classList.remove("hidden");
  }

  async function executeQuickRun() {
    if (!state.currentJobId || !state.quickRunArtifact) return;
    const args = $("qr-args").value;
    $("qr-output").textContent = "Đang chạy trong container Docker...";
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(state.currentJobId)}/quick-run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ artifact: state.quickRunArtifact, args }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      $("qr-output").textContent =
        `$ ${data.command}\n[Exit code: ${data.exit_code}]\n\n` +
        (data.stdout || "") +
        (data.stderr ? `\n--- STDERR ---\n${data.stderr}` : "");
    } catch (err) {
      $("qr-output").textContent = `Lỗi: ${err.message}`;
    }
  }

  /* ==================== EVENT BINDINGS ==================== */
  $("tab-live").addEventListener("click", () => setMode("live"));
  $("tab-replay").addEventListener("click", () => setMode("replay"));
  $("subtab-verify").addEventListener("click", () => setVerifySubtab("verify"));
  $("subtab-dockerfile").addEventListener("click", () => setVerifySubtab("dockerfile"));
  $("btn-refresh-health").addEventListener("click", refreshHealth);

  $("input-repo-url").addEventListener("input", (e) => autoDetectBenchmarkTargets(e.target.value));
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("input-repo-url").value = btn.dataset.url;
      autoDetectBenchmarkTargets(btn.dataset.url);
    });
  });

  $("build-form").addEventListener("submit", startLiveBuild);
  $("btn-cancel-build").addEventListener("click", cancelLiveBuild);

  $("replay-run-select").addEventListener("change", populateReplayProjects);
  $("btn-replay-play").addEventListener("click", () => startReplay());
  $("btn-replay-stop").addEventListener("click", stopReplay);

  document.querySelectorAll(".spotlight-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetProj = btn.dataset.project.toLowerCase();
      const found =
        state.replayItems.find((it) => it.run === "benchmark_100" && it.project.toLowerCase() === targetProj) ||
        state.replayItems.find((it) => it.project.toLowerCase() === targetProj);
      if (found) {
        $("replay-run-select").value = found.run;
        populateReplayProjects();
        $("replay-project-select").value = found.id;
        startReplay(found.id);
      } else {
        alert(`Không tìm thấy log của ${btn.dataset.project} trong outputs/runs/`);
      }
    });
  });

  $("btn-expand-all").addEventListener("click", () => {
    document.querySelectorAll("#timeline-container details.step-obs").forEach((d) => (d.open = true));
  });
  $("btn-collapse-all").addEventListener("click", () => {
    document.querySelectorAll("#timeline-container details.step-obs").forEach((d) => (d.open = false));
  });

  $("btn-copy-dockerfile").addEventListener("click", async () => {
    if (!state.currentDockerfile) return;
    await navigator.clipboard.writeText(state.currentDockerfile);
    $("btn-copy-dockerfile").textContent = "Đã copy";
    setTimeout(() => ($("btn-copy-dockerfile").textContent = "Copy"), 1500);
  });

  $("btn-download-dockerfile").addEventListener("click", () => {
    if (!state.currentDockerfile) return;
    const blob = new Blob([state.currentDockerfile], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `Dockerfile.${state.currentProjectName || "project"}`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  $("qr-close").addEventListener("click", () => $("quickrun-modal").classList.add("hidden"));
  $("qr-exec").addEventListener("click", executeQuickRun);
  document.querySelectorAll(".qr-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("qr-args").value = btn.dataset.args;
      executeQuickRun();
    });
  });

  /* ==================== INIT ==================== */
  refreshHealth();
  loadBenchmarkProjects();
  loadReplayList();
})();
