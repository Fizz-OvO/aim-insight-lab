// AIM Insight Lab Phase 2 フロントエンドコントローラ

const $ = (id) => document.getElementById(id);

// 起動時セッション・トークンを同一オリジンの状態変更リクエストへ自動付与
(function installAimTokenFetch() {
  const meta = document.querySelector('meta[name="aim-token"]');
  const token = meta ? meta.getAttribute("content") : "";
  if (!token || typeof window.fetch !== "function") return;
  const origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    const url = typeof input === "string" ? input : input?.url || "";
    const method = (init?.method || (typeof input !== "string" && input?.method) || "GET").toUpperCase();
    let isSameOrigin = false;
    try {
      isSameOrigin = new URL(url, window.location.origin).origin === window.location.origin;
    } catch (_) {
      isSameOrigin = false;
    }
    if (isSameOrigin && ["POST", "PUT", "DELETE", "PATCH"].includes(method)) {
      const nextInit = { ...(init || {}) };
      const headers = new Headers(nextInit.headers || (typeof input !== "string" ? input?.headers : undefined) || {});
      if (!headers.has("X-AIM-Token")) headers.set("X-AIM-Token", token);
      nextInit.headers = headers;
      return origFetch(input, nextInit);
    }
    return origFetch(input, init);
  };
})();

const esc = (v) =>
  String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

// チャートインスタンス
let latestMetricChart = null;
let unifiedTrendChart = null;
let cohensChart = null;
let radarChart = null;
let fatigueChart = null;
let velocityWaveChart = null;
let autoSessionChart = null;
let categoryProfileChart = null;
let valStopHistChart = null;
let armWristBarChart = null;

// UI状態
let currentDashboardData = null;
let currentSessions = [];
let currentTrendMode = "same_scenario";
let currentCohensMode = "all";
let currentUnitMode = "deg";
let currentDirBins = "8";
let currentDirOverlay = "overall";
let currentProfileGranularity = "weekly";
let currentHcMapMode = "hit";
let currentHcInteractMode = "home";
let currentHcGrid = null;
let hcPreviewTimer = null;
let selectedRunId = null;
let selectedDate = null;
let lastLiveSignature = null;
let lastSyncedSessionId = null;

// Trajectory 状態
let currentEventDetail = null;
let currentGhostTrajs = [];
let hoveredPointIndex = null;

// カテゴリ別の主要指標（上段大カードに表示する3〜4指標）
const PRIMARY_METRIC_KEYS = {
  tracking: ["tracking_velocity_sd", "reversal_latency_ms", "jerk_rms", "on_shot_drift_dynamic"],
  switching: ["path_efficiency", "overshoot_ratio", "micro_correction_ms", "jerk_rms"],
  clicking: ["path_efficiency", "overshoot_ratio", "on_shot_drift_px", "confirm_time_ms"],
};

// ------------------------------------------------------------------
// ピルグループ・タブ・ドロワー制御
// ------------------------------------------------------------------
function setupPillGroup(groupId, onChange) {
  const el = $(groupId);
  if (!el) return;
  el.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      if (onChange) onChange(btn.dataset.val);
    });
  });
}

function getPillValue(groupId) {
  const active = $(groupId)?.querySelector(".pill.active");
  return active ? active.dataset.val : null;
}

function setPillValue(groupId, val) {
  const strVal = String(val);
  $(groupId)?.querySelectorAll(".pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.val === strVal);
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "trajectory" && currentEventDetail) {
    renderTrajectoryAndWave(currentEventDetail);
  }
  if (tabName === "handcam") {
    if (currentDashboardData) renderHandCamAnalytics(currentDashboardData.handcam_analytics, currentDashboardData.handcam_status);
  }
}

function openDrawer() {
  $("settingsDrawer").classList.add("open");
  $("drawerBackdrop").classList.remove("hidden");
}

function closeDrawer() {
  $("settingsDrawer").classList.remove("open");
  $("drawerBackdrop").classList.add("hidden");
}

// ------------------------------------------------------------------
// ダッシュボード取得＆全体描画
// ------------------------------------------------------------------
async function loadDashboard() {
  const scenario = $("scenarioFilter").value;
  const params = new URLSearchParams({
    dir_bins: currentDirBins,
    cohens_mode: currentCohensMode,
    unit_mode: currentUnitMode,
    profile_granularity: currentProfileGranularity,
  });
  if (scenario && scenario !== "ALL") params.set("scenario", scenario);
  if (selectedRunId) params.set("run_id", selectedRunId);
  if (selectedDate) params.set("date_filter", selectedDate);

  const res = await fetch(`/api/dashboard?${params.toString()}`);
  if (!res.ok) return;
  const data = await res.json();
  currentDashboardData = data;

  updateHeaderStatus(data);
  updateScenarioOptions(data.scenarios, scenario);
  updateSessionSelect(data.sessions);
  updateLoggerUI(data.logger_status);
  updateScannerUI(data.scanner_status);
  updateAppSettingsUI(data.app_settings);
  updateDemoButtonEmphasis(data.summary?.run_count ?? 0);
  updateCrossFilterUI(data.latest_comparison);

  // Tab 1: Session
  renderLatestComparison(data.latest_comparison);
  renderUnifiedTrend(data.trend_series, data.latest_comparison, data.milestones || []);
  renderFatigueMini(data.session_fatigue_mini);
  renderRecentRuns(data.recent_runs);

  // Tab 2: Deep Dive
  renderDailyHeatmap(data.daily_heatmap);
  renderProgress(data.progress);
  renderBenchmarks(data.benchmarks);
  renderPadUsage(data.pad_usage);
  renderSensitivityCandidates(data.sensitivity_candidates);
  renderVrf(data.vrf);
  renderSummary(data.summary, data.latest_comparison?.aim_category || "clicking");
  renderGoodVsBad(data.good_vs_bad);
  renderDirectionBias(data.bias_8dir);
  renderFatigue(data.fatigue);
  renderSettingsComparison(data.settings_comparison);
  renderInRunSegments(data.in_run_segments);
  renderAutoSessionCurve(data.auto_sessions);
  renderCategoryProfile(data.category_profile);
  renderValorantGap(data.valorant_gap);
  updateValRawOptions(data.raw_log_files || []);
  renderMilestonesList(data.milestones || []);

  // Tab 3: Trajectory
  renderRecentEvents(data.recent_events);

  // Tab 4: HandCam（ライブ制御は handcam_mp.js、右側分析テーブル＆2Dヒートマップはここで描画）
  renderHandCamAnalytics(data.handcam_analytics, data.handcam_status);
}

function updateHeaderStatus(data) {
  const dot = $("dotServer");
  const txt = $("statusDotText");
  const runs = data.summary?.run_count ?? 0;
  const evs = data.summary?.event_count ?? 0;
  const rec = data.logger_status?.recording;

  if (rec) {
    dot.className = "s-dot s-dot-rec";
    txt.textContent = `記録中 (${data.logger_status.event_count.toLocaleString()})`;
  } else if (evs > 0) {
    dot.className = "s-dot s-dot-ok";
    const tr = data.truncation;
    txt.textContent =
      tr && tr.is_truncated
        ? `${runs}ラン / 最新${tr.loaded.toLocaleString()}/${tr.total.toLocaleString()}件`
        : `${runs}ラン / ${evs}イベント`;
    txt.title = tr && tr.is_truncated ? (tr.scope || "") : "";
  } else {
    dot.className = "s-dot s-dot-warn";
    txt.textContent = `${runs}ラン / Raw未記録`;
  }
}

function updateCrossFilterUI(latestComp) {
  const pill = $("crossFilterBanner");
  const parts = [];
  if (selectedDate) parts.push(`日付: ${selectedDate}`);
  if (selectedRunId && latestComp?.ready) {
    parts.push(`ラン: ${latestComp.scenario} (${latestComp.score.latest})`);
  }
  if (parts.length > 0) {
    $("crossFilterText").textContent = `絞り込み中: ${parts.join(" / ")}`;
    pill.classList.remove("hidden");
  } else {
    pill.classList.add("hidden");
  }
}

function updateDemoButtonEmphasis(runCount) {
  const btn = $("btnSeedDemo");
  if (!btn) return;
  if (runCount === 0) {
    btn.className = "btn btn-accent btn-sm";
  } else {
    btn.className = "btn btn-secondary btn-sm";
  }
}

function updateScenarioOptions(scenarios, selected) {
  const sel = $("scenarioFilter");
  const prev = selected || "ALL";
  sel.innerHTML = '<option value="ALL">すべてのシナリオ</option>';
  (scenarios || []).forEach((sc) => {
    const opt = document.createElement("option");
    opt.value = sc.scenario;
    const tag =
      sc.aim_category === "tracking"
        ? "[Track]"
        : sc.aim_category === "switching"
        ? "[Switch]"
        : "[Click]";
    opt.textContent = `${tag} ${sc.scenario} (${sc.run_count}ラン / ${sc.event_count}件)`;
    sel.appendChild(opt);
  });
  sel.value = [...sel.options].some((o) => o.value === prev) ? prev : "ALL";
}

function updateSessionSelect(sessions) {
  currentSessions = sessions || [];
  const sel = $("sessionSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  if (currentSessions.length === 0) {
    sel.innerHTML = '<option value="">セッションなし</option>';
    return;
  }
  currentSessions.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    const dt = new Date(s.started_at_ms).toLocaleString("ja-JP", {
      month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
    });
    opt.textContent = `${s.session_id} (${dt})`;
    sel.appendChild(opt);
  });
  const nextId = currentSessions.some((s) => s.session_id === prev)
    ? prev
    : currentSessions[0].session_id;
  sel.value = nextId;
  if (nextId !== lastSyncedSessionId) {
    lastSyncedSessionId = nextId;
    syncConditionFormFromSession(nextId);
  }
}

function syncConditionFormFromSession(sessionId) {
  const s = currentSessions.find((x) => x.session_id === sessionId);
  if (!s || !s.tags) return;
  setPillValue("eyeFatigueGroup", s.tags.eye_fatigue ?? 3);
  setPillValue("handFeelGroup", s.tags.hand_feel ?? "normal");
  setPillValue("warmupGroup", s.tags.warmup ? "true" : "false");
  setPillValue("focusTagGroup", s.tags.focus_tag ?? "normal");
  $("condNote").value = s.tags.note || "";
  $("condSummaryPreview").textContent =
    `疲労Lv${s.tags.eye_fatigue ?? 3} / 手:${s.tags.hand_feel ?? "normal"} / ${s.tags.warmup ? "WU済" : "WU未"}`;
}

function updateAppSettingsUI(cfg) {
  if (!cfg) return;
  if (document.activeElement !== $("cfgFireTriggers")) {
    $("cfgFireTriggers").value = (cfg.fire_triggers || ["LMB"]).join(", ");
  }
  if (document.activeElement !== $("cfgDefaultCm")) {
    $("cfgDefaultCm").value = cfg.default_cm_per_360 ?? 40;
  }
  if (document.activeElement !== $("cfgDefaultDpi")) {
    $("cfgDefaultDpi").value = cfg.default_dpi ?? 800;
  }
  $("cfgSmoothing").value = cfg.smoothing_method || "savgol";
  if (document.activeElement !== $("cfgEvxlUrl")) {
    $("cfgEvxlUrl").value = cfg.evxl_profile_url || "";
  }
  if (document.activeElement !== $("cfgPadWidthCm")) {
    $("cfgPadWidthCm").value = cfg.pad_width_cm ?? 0;
  }
  if (document.activeElement !== $("cfgPadHeightCm")) {
    $("cfgPadHeightCm").value = cfg.pad_height_cm ?? 0;
  }
  if (document.activeElement !== $("cfgVrfDir")) {
    $("cfgVrfDir").value = cfg.vrf_dir || "";
  }
  if (document.activeElement !== $("cfgVrfParser")) {
    $("cfgVrfParser").value = cfg.vrf_parser_command || "";
  }
  if (document.activeElement !== $("cfgVrfSubject")) {
    $("cfgVrfSubject").value = "";
    $("cfgVrfSubject").placeholder = cfg.vrf_subject_configured
      ? "設定済み（変更時のみ入力、clearで削除）"
      : "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx";
  }
}

function updateLoggerUI(status) {
  if (!status) return;
  const badge = $("loggerBadge");
  const detail = $("loggerDetail");
  const btnWatch = $("btnToggleWatch");
  const btnRec = $("btnManualRec");

  if (status.recording) {
    badge.className = "badge badge-rec";
    badge.textContent = `記録中 (${status.active_app})`;
    detail.textContent = `${status.active_session_id} / ${status.event_count.toLocaleString()}件`;
    btnRec.textContent = "手動計測 停止";
    btnRec.className = "btn btn-danger btn-sm";
  } else {
    badge.className = "badge badge-idle";
    badge.textContent = status.watching ? "監視中" : "停止中";
    detail.textContent = status.watching
      ? "KovaaK's / VALORANT の起動を待機中"
      : "自動監視 ON または手動開始で記録";
    btnRec.textContent = "手動計測 開始";
    btnRec.className = "btn btn-secondary btn-sm";
  }
  btnWatch.textContent = status.watching ? "自動監視 OFF" : "自動監視 ON";
}

function updateScannerUI(st) {
  if (!st) return;
  const input = $("statsDirInput");
  if (document.activeElement !== input) input.value = st.stats_dir || "";
  const badge = $("scannerBadge");
  const btnWatch = $("btnToggleAutoScan");
  if (st.watching) {
    badge.className = "badge badge-rec";
    badge.textContent = `ON (${st.poll_interval_sec}s)`;
    btnWatch.textContent = "自動スキャン OFF";
    btnWatch.className = "btn btn-danger btn-sm";
  } else {
    badge.className = st.folder_exists ? "badge badge-info" : "badge badge-idle";
    badge.textContent = st.folder_exists ? "検出済" : "未設定";
    btnWatch.textContent = "自動スキャン ON";
    btnWatch.className = "btn btn-accent btn-sm";
  }
  if (st.last_scan) {
    const ls = st.last_scan;
    let text =
      `CSV ${ls.total_csv_found}件 / 新規 +${ls.imported_runs}ラン / Raw突合 +${ls.inserted_events}件`;
    if (ls.skipped_failed > 0) text += ` / 読込失敗 ${ls.skipped_failed}件（隔離中）`;
    if (ls.retry_pending > 0) text += ` / 再試行待ち ${ls.retry_pending}件`;
    if (ls.deferred_recent > 0) text += ` / 待機中 ${ls.deferred_recent}件`;
    if (ls.error_count > 0) text += ` / エラー ${ls.error_count}件`;
    $("scannerSummary").textContent = text;
  }
}

// ------------------------------------------------------------------
// Tab 1: Session（最新比較ダイバージングバー・統合推移・疲労ミニ）
// ------------------------------------------------------------------
function renderLatestComparison(comp) {
  const titleEl = $("latestCompTitle");
  const badgeEl = $("latestCompBadge");
  const kpiRow = $("latestKpiRow");
  const diffsEl = $("latestMetricDiffs");
  const chartWrap = $("latestMetricChartWrap");
  if (latestMetricChart) latestMetricChart.destroy();

  if (!comp || !comp.ready) {
    titleEl.textContent = "最新プレイ vs 過去平均";
    badgeEl.textContent = "-";
    kpiRow.innerHTML = '<div class="muted-text">ランデータがありません。</div>';
    chartWrap.classList.add("hidden");
    diffsEl.innerHTML = "";
    return;
  }

  titleEl.textContent = `${comp.scenario}`;
  const catLabel = comp.aim_category_label ? ` / ${comp.aim_category_label}` : "";
  if (comp.score.is_new_best) {
    badgeEl.className = "badge badge-rec";
    badgeEl.textContent = `自己ベスト${catLabel}`;
  } else {
    badgeEl.className = "badge badge-info";
    badgeEl.textContent = `${comp.scenario_run_count}ラン中${catLabel}`;
  }

  const fmtDiff = (val, unit, higherGood) => {
    if (val == null) return '<span class="diff-neutral">初回</span>';
    const sign = val > 0 ? "+" : "";
    const cls = Math.abs(val) < 1e-6 ? "diff-neutral" : (higherGood ? val > 0 : val < 0) ? "diff-better" : "diff-worse";
    return `<span class="${cls}">平均比 ${sign}${val}${unit}</span>`;
  };

  const sc = comp.score;
  const acc = comp.accuracy;
  const ttk = comp.ttk_ms;
  kpiRow.innerHTML = `
    <div class="latest-kpi-box">
      <div class="lk-label">スコア (平均 ${sc.past_avg ?? "-"} / Best ${sc.best})</div>
      <div class="lk-val">${sc.latest}</div>
      <div class="lk-sub">${fmtDiff(sc.diff, "", true)}</div>
    </div>
    <div class="latest-kpi-box">
      <div class="lk-label">命中率 (平均 ${acc.past_avg != null ? acc.past_avg + "%" : "-"})</div>
      <div class="lk-val">${acc.latest != null ? acc.latest + "%" : "-"}</div>
      <div class="lk-sub">${fmtDiff(acc.diff, "%", true)}</div>
    </div>
    <div class="latest-kpi-box">
      <div class="lk-label">平均TTK (平均 ${ttk.past_avg != null ? ttk.past_avg + "ms" : "-"})</div>
      <div class="lk-val">${ttk.latest != null ? ttk.latest + "ms" : "-"}</div>
      <div class="lk-sub">${fmtDiff(ttk.diff, "ms", false)}</div>
    </div>
  `;

  const diffs = comp.metric_diffs || [];
  const divItems = diffs.filter((m) => m.toward_good_z != null);
  if (divItems.length > 0) {
    chartWrap.classList.remove("hidden");
    const maxAbs = Math.max(1.5, ...divItems.map((m) => Math.abs(m.toward_good_z)));
    const axisLimit = Math.ceil(maxAbs * 10) / 10;

    latestMetricChart = new Chart($("latestMetricChart"), {
      type: "bar",
      data: {
        labels: divItems.map((m) => m.label),
        datasets: [
          {
            label: "← 不調帯方向 ｜ 好調帯方向 → (SD)",
            data: divItems.map((m) => m.toward_good_z),
            backgroundColor: divItems.map((m) =>
              m.toward_good_z >= 0 ? "rgba(52, 211, 153, 0.8)" : "rgba(251, 113, 133, 0.8)"
            ),
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            min: -axisLimit,
            max: axisLimit,
            grid: { color: (ctx) => (ctx.tick.value === 0 ? "#64748b" : "#1e293b") },
            ticks: { color: "#94a3b8", callback: (v) => `${v > 0 ? "+" : ""}${v}σ` },
          },
          y: { grid: { display: false }, ticks: { color: "#e2e8f0" } },
        },
        plugins: {
          legend: { labels: { color: "#cbd5e1", boxWidth: 10 } },
          tooltip: {
            callbacks: {
              afterLabel: (ctx) => {
                const m = divItems[ctx.dataIndex];
                return m
                  ? `今回: ${m.latest}${m.unit} / 過去平均: ${m.past_avg}${m.unit} (差 ${m.diff > 0 ? "+" : ""}${m.diff}${m.unit})`
                  : "";
              },
            },
          },
        },
      },
    });
  } else {
    chartWrap.classList.add("hidden");
  }

  if (!diffs.length) {
    diffsEl.innerHTML = '<div class="muted-text" style="grid-column: 1 / -1;">Raw Input未紐付けラン</div>';
    return;
  }

  diffsEl.innerHTML = diffs
    .slice(0, 8)
    .map((m) => {
      const cls = m.status === "better" ? "diff-better" : m.status === "worse" ? "diff-worse" : "diff-neutral";
      // ±1.0 SD 超過上位2指標のみ枠ハイライト（数値差分のみ提示）
      const sigCls =
        m.highlight_rank != null
          ? m.status === "better"
            ? "sig-better"
            : "sig-worse"
          : "";
      const zTxt = m.z_score != null ? ` (${m.z_score > 0 ? "+" : ""}${m.z_score}σ)` : "";
      const diffTxt =
        m.diff != null ? `${m.diff > 0 ? "+" : ""}${m.diff}${m.unit}${zTxt}` : "初回Raw";
      return `
        <div class="diff-chip ${sigCls}">
          <div class="dc-name">${m.label}</div>
          <div class="dc-val">${m.latest}${m.unit}</div>
          <div class="${cls}">${diffTxt}</div>
        </div>
      `;
    })
    .join("");
}

function renderUnifiedTrend(trendSeries, latestComp, milestones = []) {
  const canvas = $("unifiedTrendChart");
  if (!canvas) return;
  if (unifiedTrendChart) unifiedTrendChart.destroy();

  const points = (trendSeries && trendSeries[currentTrendMode]) || [];
  const modeTitles = {
    same_scenario: `${latestComp?.scenario || "同一シナリオ"} 推移`,
    recent_30: "直近30ラン 推移",
    today_session: "今日のセッション 推移",
  };
  $("trendTitle").textContent = modeTitles[currentTrendMode] || "スコア推移";
  if (!points.length) return;

  // 推移グラフ上に表示するマイルストーン縦破線（期間内に収まるもの）
  const tMin = points[0].started_at_ms;
  const tMax = points[points.length - 1].started_at_ms;
  const visibleMilestones = (milestones || [])
    .filter((m) => m.date_ms >= tMin && m.date_ms <= tMax + 86400000)
    .map((m) => {
      let bestIdx = 0;
      let bestDiff = Infinity;
      points.forEach((p, idx) => {
        const d = Math.abs(p.started_at_ms - m.date_ms);
        if (d < bestDiff) { bestDiff = d; bestIdx = idx; }
      });
      return { idx: bestIdx, label: m.label };
    });

  const milestonePlugin = {
    id: "milestoneLines",
    afterDatasetsDraw(chart) {
      if (!visibleMilestones.length) return;
      const { ctx, chartArea, scales } = chart;
      ctx.save();
      ctx.strokeStyle = "rgba(251, 191, 36, 0.75)";
      ctx.fillStyle = "#fbbf24";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.font = "11px sans-serif";
      visibleMilestones.forEach((ms) => {
        const x = scales.x.getPixelForValue(ms.idx);
        ctx.beginPath();
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();
        ctx.fillText(ms.label, x + 4, chartArea.top + 12);
      });
      ctx.restore();
    },
  };

  const labels = points.map((p) => {
    const d = new Date(p.started_at_ms);
    return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  });

  const datasets = [
    {
      label: "スコア",
      data: points.map((p) => p.score),
      borderColor: "#38bdf8",
      backgroundColor: "rgba(56, 189, 248, 0.12)",
      fill: true,
      tension: 0.2,
      pointRadius: points.map((p) => (p.is_active ? 7 : p.event_count > 0 ? 4.5 : 3)),
      pointBackgroundColor: points.map((p) =>
        p.is_active ? "#fbbf24" : p.event_count > 0 ? "#34d399" : "#38bdf8"
      ),
      pointBorderColor: points.map((p) => (p.is_active ? "#ffffff" : "transparent")),
      pointBorderWidth: 2,
    },
  ];

  if (currentTrendMode === "same_scenario" && latestComp?.ready) {
    const avgV = latestComp.score.past_avg ?? latestComp.score.latest;
    const bestV = latestComp.score.best;
    datasets.push(
      {
        label: `過去平均 (${avgV})`,
        data: points.map(() => avgV),
        borderColor: "#94a3b8",
        borderDash: [6, 4],
        borderWidth: 1.6,
        pointRadius: 0,
        fill: false,
      },
      {
        label: `自己ベスト (${bestV})`,
        data: points.map(() => bestV),
        borderColor: "#34d399",
        borderDash: [4, 4],
        borderWidth: 1.6,
        pointRadius: 0,
        fill: false,
      }
    );
  }

  unifiedTrendChart = new Chart(canvas, {
    type: "line",
    data: { labels, datasets },
    plugins: [milestonePlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      onClick: (_, elements) => {
        if (!elements.length) return;
        const idx = elements[0].index;
        const clicked = points[idx];
        if (clicked && clicked.run_id) {
          selectedRunId = clicked.run_id;
          loadDashboard();
        }
      },
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8", maxRotation: 35 } },
        y: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
      },
      plugins: {
        legend: { labels: { color: "#cbd5e1", boxWidth: 12 } },
        tooltip: {
          callbacks: {
            afterLabel: (ctx) => {
              if (ctx.datasetIndex !== 0) return "";
              const p = points[ctx.dataIndex];
              return p
                ? `${p.scenario} | 命中率: ${p.accuracy ?? "-"}% | Raw: ${p.event_count}件`
                : "";
            },
          },
        },
      },
    },
  });
}

function renderFatigueMini(mini) {
  const el = $("fatigueMiniGrid");
  if (!el || !mini) return;
  const rel = mini.avg_rel_score_pct;
  const relCls = rel == null ? "diff-neutral" : rel >= 0 ? "diff-better" : "diff-worse";
  const jk = mini.jerk_half_delta_pct;
  const jkCls = jk == null ? "diff-neutral" : jk <= 0 ? "diff-better" : "diff-worse";
  el.innerHTML = `
    <div class="mini-kpi-box">
      <div class="lk-label">今日ラン数 / 経過</div>
      <div class="lk-val">${mini.today_run_count}ラン <span class="muted-text" style="font-size:0.82rem;">(${mini.session_span_min}分)</span></div>
    </div>
    <div class="mini-kpi-box">
      <div class="lk-label">過去平均比スコア</div>
      <div class="lk-val ${relCls}">${rel != null ? (rel > 0 ? "+" : "") + rel + "%" : "-"}</div>
    </div>
    <div class="mini-kpi-box" style="grid-column: 1 / -1;">
      <div class="lk-label">セッション前半→後半 Jerk変化率</div>
      <div class="lk-val ${jkCls}">${jk != null ? (jk > 0 ? "+" : "") + jk + "%" : "データ蓄積中"}</div>
    </div>
  `;
}

function renderRecentRuns(runs) {
  const tbody = $("recentRunsBody");
  if (!tbody) return;
  if (!runs || !runs.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted-text">ランデータがありません。</td></tr>';
    return;
  }
  tbody.innerHTML = "";
  runs.forEach((r) => {
    const tr = document.createElement("tr");
    const dt = new Date(r.started_at_ms).toLocaleString("ja-JP", {
      month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
    });
    let rankHtml = '<span class="muted-text">- (1件)</span>';
    if (r.is_best) {
      rankHtml = '<span style="color:#34d399;font-weight:700">TOP (1%)</span>';
    } else if (r.top_percent != null) {
      const col = r.top_percent <= 20 ? "#34d399" : r.top_percent >= 80 ? "#fb7185" : "#e2e8f0";
      rankHtml = `<span style="color:${col};font-weight:600">上位 ${r.top_percent}%</span>`;
    }
    tr.innerHTML = `
      <td>${dt}</td>
      <td>${esc(r.scenario)}</td>
      <td><strong>${r.score}</strong></td>
      <td>${r.accuracy != null ? r.accuracy + "%" : "-"}</td>
      <td>${r.avg_ttk_ms != null ? r.avg_ttk_ms + "ms" : "-"}</td>
      <td>${r.kills ?? "-"}</td>
      <td>${rankHtml}</td>
    `;
    tr.addEventListener("click", () => {
      selectedRunId = r.run_id;
      loadDashboard();
    });
    tbody.appendChild(tr);
  });
}

// ------------------------------------------------------------------
// Tab 2: Deep Dive（種別連動9指標・Cohen's d・8/16方向・崩れ・設定別）
// ------------------------------------------------------------------
function renderProgress(progress) {
  const insight = $("progressInsight");
  const wrap = $("progressTableWrap");
  if (!insight || !wrap) return;
  const rows = progress?.rows || [];
  if (!rows.length) {
    insight.textContent = "KovaaK'sランがまだありません。CSVを取り込むとシナリオ別に判定します。";
    wrap.innerHTML = "";
    return;
  }
  const c = progress.counts || {};
  insight.textContent =
    `停滞疑い ${c.plateau_suspected || 0}件 / 鈍化 ${c.slowing || 0}件 / 成長中 ${c.growing || 0}件 / 判定保留 ${c.hold || 0}件 / データ不足 ${c.insufficient || 0}件` +
    (progress.scenario_count > rows.length ? `（全${progress.scenario_count}シナリオ中${rows.length}件表示）` : "") +
    `（判定には${progress.criteria?.min_days ?? 10}日分・${progress.criteria?.min_span_days ?? 21}日以上必要）。` +
    (progress.note || "");
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const tbody = document.createElement("tbody");
  const head = document.createElement("tr");
  ["シナリオ", "判定", "傾き（週）", "95%区間", "直近中央値", "データ", "根拠"].forEach((h) => {
    const th = document.createElement("th");
    th.textContent = h;
    head.appendChild(th);
  });
  thead.appendChild(head);
  table.appendChild(thead);
  table.appendChild(tbody);
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    const fmt = (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(2)}%`;
    const slope = r.slope_pct_per_week != null ? fmt(r.slope_pct_per_week) : "-";
    const ci = r.ci95_pct_per_week ? `[${fmt(r.ci95_pct_per_week[0])}, ${fmt(r.ci95_pct_per_week[1])}]` : "-";
    const cells = [
      r.scenario,
      r.label,
      slope,
      ci,
      r.recent_median_score ?? "-",
      `${r.day_count}日 / ${r.run_count}ラン / ${r.span_days}日間`,
      r.explanation || "",
    ];
    cells.forEach((v) => {
      const td = document.createElement("td");
      td.textContent = String(v);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  wrap.innerHTML = "";
  wrap.appendChild(table);
}

function renderBenchmarks(benchmarks) {
  const insight = $("benchmarkInsight");
  const wrap = $("benchmarkTableWrap");
  if (!insight || !wrap) return;
  benchmarks = benchmarks || {};
  const tables = benchmarks.tables || [];
  const errors = benchmarks.load_errors || [];
  wrap.innerHTML = "";
  if (!tables.length) {
    insight.textContent =
      "基準表がまだありません。出典を確認した閾値を data/benchmarks/*.json に置くと、シナリオ別ランクを表示します（形式は benchmarks/voltaic_s5_5.template.json）。" +
      (benchmarks.evxl_profile_url ? ` evxl: ${benchmarks.evxl_profile_url}` : "") +
      (errors.length ? ` 読み込みエラー: ${errors.join(" / ")}` : "");
    return;
  }
  insight.textContent =
    tables.map((t) => {
      const o = t.overall || {};
      const overall = o.status === "ranked"
        ? `全体 ${o.label}${o.next_rank && o.gap_pct != null ? `（次 ${o.next_rank} まであとPB比+${o.gap_pct}%）` : ""}`
        : "全体 データ不足";
      return `${t.name}${t.version ? ` (${t.version})` : ""}: ${overall} / ${t.ranked_count}/${t.scenario_count}シナリオ判定`;
    }).join("　") +
    (benchmarks.evxl_profile_url ? `　evxl: ${benchmarks.evxl_profile_url}` : "") +
    `（判定には${benchmarks.criteria?.min_runs ?? 3}ラン以上必要）。` +
    (benchmarks.note || "") +
    (errors.length ? ` 読み込みエラー: ${errors.join(" / ")}` : "");
  tables.forEach((t) => {
    const caption = document.createElement("div");
    caption.className = "muted-text";
    caption.textContent =
      `${t.name}${t.version ? ` (${t.version})` : ""}` +
      (t.source_url ? ` 出典: ${t.source_url}` : "") +
      (t.retrieved_at ? ` 取得: ${t.retrieved_at}` : "");
    wrap.appendChild(caption);
    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const tbody = document.createElement("tbody");
    const head = document.createElement("tr");
    ["シナリオ", "ランク", "PB", "直近中央値", "次ランク", "あと（PB比）", "データ", "根拠"].forEach((h) => {
      const th = document.createElement("th");
      th.textContent = h;
      head.appendChild(th);
    });
    thead.appendChild(head);
    table.appendChild(thead);
    table.appendChild(tbody);
    (t.rows || []).forEach((r) => {
      const tr = document.createElement("tr");
      const cells = [
        r.category ? `${r.scenario}（${r.category}）` : r.scenario,
        r.label,
        r.personal_best ?? "-",
        r.recent_median_score ?? "-",
        r.next_rank ? `${r.next_rank} (${r.next_threshold})` : "-",
        r.gap_pct != null ? `+${r.gap_pct}%` : "-",
        `${r.day_count}日 / ${r.run_count}ラン${r.pb_day ? ` / PB ${r.pb_day}` : ""}`,
        r.explanation || "",
      ];
      cells.forEach((v) => {
        const td = document.createElement("td");
        td.textContent = String(v);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    wrap.appendChild(table);
  });
}

function renderSensitivityCandidates(sc) {
  const insight = $("sensCandInsight");
  const wrap = $("sensCandTableWrap");
  if (!insight || !wrap) return;
  sc = sc || {};
  wrap.innerHTML = "";
  const cur = sc.current;
  const curText = cur
    ? `現在 ${cur.cm360} cm/360${cur.valorant_sens != null ? `（VALORANT ${cur.valorant_sens}）` : ""} / ${cur.day_count}日・${cur.run_count}ラン。`
    : "";
  insight.textContent = curText + (sc.explanation || "") + (sc.note ? ` ${sc.note}` : "");
  const candidates = sc.candidates || [];
  if (candidates.length) {
    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const tbody = document.createElement("tbody");
    const head = document.createElement("tr");
    ["候補", "現在比", "優先度", "根拠", "期待される変化", "判定方法（A/B条件）"].forEach((h) => {
      const th = document.createElement("th");
      th.textContent = h;
      head.appendChild(th);
    });
    thead.appendChild(head);
    table.appendChild(thead);
    table.appendChild(tbody);
    candidates.forEach((c) => {
      const tr = document.createElement("tr");
      const ab = c.ab_condition || {};
      const cells = [
        `${c.cm360} cm/360${c.valorant_sens != null ? `（VALORANT ${c.valorant_sens}）` : ""}`,
        `${c.delta_pct > 0 ? "+" : ""}${c.delta_pct}%`,
        c.priority === "primary" ? "優先" : "探索",
        c.reason || "",
        c.expected_change || "",
        `${ab.order || ""} / シナリオ: ${(ab.scenarios || []).join(", ") || "-"} / 条件ごと${ab.min_runs_per_condition ?? "-"}ラン以上・${ab.min_days ?? "-"}日以上。${ab.judge || ""}`,
      ];
      cells.forEach((v) => {
        const td = document.createElement("td");
        td.textContent = String(v);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    wrap.appendChild(table);
  }
  const history = sc.history || [];
  if (history.length) {
    const caption = document.createElement("div");
    caption.className = "muted-text";
    caption.textContent =
      "感度履歴（観察値・交絡あり）: " +
      history.map((h) =>
        `${h.cm360} cm/360（現在比${h.delta_pct_vs_current > 0 ? "+" : ""}${h.delta_pct_vs_current}%、${h.day_count}日・${h.run_count}ラン` +
        (h.adjusted_diff_pct != null
          ? `、シナリオ調整済み ${h.adjusted_diff_pct > 0 ? "+" : ""}${h.adjusted_diff_pct}%` +
            (h.adjusted_ci95_pct ? ` [${h.adjusted_ci95_pct[0]}, ${h.adjusted_ci95_pct[1]}]` : "")
          : "、比較データ不足") +
        "）"
      ).join(" / ");
    wrap.appendChild(caption);
  }
}

function renderVrf(vrf) {
  const insight = $("vrfInsight");
  const wrap = $("vrfTableWrap");
  if (!insight || !wrap) return;
  vrf = vrf || {};
  const cfg = vrf.configured || {};
  const matches = (vrf.matches || []).filter((m) => m.status === "ok");
  const agg = vrf.aggregate || {};
  wrap.innerHTML = "";
  if (!matches.length) {
    const missing = [
      cfg.folder ? null : ".vrfフォルダ",
      cfg.parser ? null : "外部パーサーコマンド",
      cfg.subject ? null : "本人subject",
    ].filter(Boolean);
    insight.textContent =
      (missing.length
        ? `未設定: ${missing.join(" / ")}。${vrf.setup_hint || ""}`
        : `.vrfファイル ${vrf.files_found ?? 0}件。まだ取り込まれていません。「.vrfを取り込む」を押してください。`) +
      (agg.excluded_count ? ` subject不一致で除外 ${agg.excluded_count}試合。` : "") +
      ((vrf.load_errors || []).length ? ` 読み込みエラー: ${vrf.load_errors.join(" / ")}` : "");
    return;
  }
  insight.textContent =
    `通算 ${agg.match_count}試合 ${agg.wins}勝${agg.losses}敗 / K/D ${agg.kd ?? "-"}（${agg.kills}K/${agg.deaths}D）` +
    ` / HS率 ${agg.hs_rate_pct != null ? agg.hs_rate_pct + "%" : "-"}（${agg.head_hits}/${agg.hits}ヒット）` +
    ` / 停止率 ${agg.stop_rate_pct ?? "-"}%（射撃${agg.shots}発）` +
    (agg.excluded_count ? ` / subject不一致で除外 ${agg.excluded_count}試合` : "") +
    ((vrf.load_errors || []).length ? ` 読み込みエラー: ${vrf.load_errors.join(" / ")}` : "") +
    `。${vrf.note || ""}`;
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const tbody = document.createElement("tbody");
  const head = document.createElement("tr");
  ["ファイル", "マップ", "エージェント", "勝敗", "K/D", "HS率", "停止率", "射撃/ヒット"].forEach((h) => {
    const th = document.createElement("th");
    th.textContent = h;
    head.appendChild(th);
  });
  thead.appendChild(head);
  table.appendChild(thead);
  table.appendChild(tbody);
  matches.forEach((m) => {
    const tr = document.createElement("tr");
    const score = m.score_own != null ? ` ${m.score_own}-${m.score_enemy}` : "";
    const result = m.result === "win" ? `勝${score}` : m.result === "loss" ? `敗${score}` : m.result === "draw" ? `分${score}` : "未対応";
    const cells = [
      m.source_file || m.file || "-",
      m.map_name || m.map_codename || "不明",
      m.agent || "-",
      result,
      `${m.kills}/${m.deaths} (${m.kd ?? "-"})`,
      m.hs_rate_pct != null ? `${m.hs_rate_pct}%` : "-",
      m.stop_rate_pct != null ? `${m.stop_rate_pct}%` : "-",
      `${m.shots}/${m.hits}`,
    ];
    cells.forEach((v) => {
      const td = document.createElement("td");
      td.textContent = String(v);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  wrap.appendChild(table);
}

function renderPadUsage(pad) {
  const insight = $("padUsageInsight");
  const grid = $("padUsageGrid");
  const detail = $("padUsageDetail");
  if (!insight || !grid || !detail) return;
  grid.innerHTML = "";
  detail.textContent = "";
  pad = pad || {};
  if (!pad.ready) {
    insight.textContent =
      `データ不足: handcam射撃位置が${pad.event_count ?? 0}件（判定には${pad.criteria?.min_events ?? 30}件以上必要）。` +
      "HandCamを有効にして記録すると使用域を表示します。";
    return;
  }
  const er = pad.effective_range || {};
  const bias = pad.bias_pct || {};
  const edge = pad.edge_share_pct || {};
  const guide = pad.sensitivity_guide || {};
  const cmText = er.width_cm != null ? `（横${er.width_cm}cm × 縦${er.height_cm ?? "-"}cm）` : "（パッド実寸未設定のため%のみ）";
  insight.textContent =
    `実効使用域 横${er.width_pct}% × 縦${er.height_pct}% ${cmText} / ` +
    `偏り 横${bias.x > 0 ? "右" : "左"}${Math.abs(bias.x ?? 0)}%・縦${bias.y > 0 ? "手前" : "奥"}${Math.abs(bias.y ?? 0)}% / ` +
    `端（外周10%）${edge.any}% / カバー率${pad.coverage_pct}% / ${pad.event_count}イベント` +
    (pad.out_of_roi_pct > 0 ? ` / ROI外${pad.out_of_roi_pct}%（ROI設定ズレの可能性）` : "");
  const cells = pad.grid?.cells || [];
  const maxShare = Math.max(...cells.map((c) => c.share_pct), 0.1);
  const byKey = new Map(cells.map((c) => [`${c.gx},${c.gy}`, c]));
  for (let gy = 0; gy < (pad.grid?.h ?? 8); gy++) {
    for (let gx = 0; gx < (pad.grid?.w ?? 10); gx++) {
      const c = byKey.get(`${gx},${gy}`);
      const div = document.createElement("div");
      const ratio = c ? c.share_pct / maxShare : 0;
      div.style.cssText =
        "aspect-ratio:1;border-radius:3px;display:flex;align-items:center;justify-content:center;" +
        `font-size:0.62rem;background:rgba(88,166,255,${(0.06 + ratio * 0.85).toFixed(2)});`;
      div.textContent = c && c.share_pct >= 1 ? `${c.share_pct}` : "";
      div.title = c ? `${c.count}件 (${c.share_pct}%)` : "0件";
      grid.appendChild(div);
    }
  }
  const t = pad.thirds_share_pct || {};
  let text =
    `三分割: 左${t.left}% / 中央${t.center_x}% / 右${t.right}%、奥${t.far}% / 中央${t.center_y}% / 手前${t.near}%。` +
    `端内訳: 左${edge.left}% 右${edge.right}% 奥${edge.far}% 手前${edge.near}%。`;
  if (guide.need_180_cm != null) {
    text += ` 感度${guide.cm_per_360}cm/360で180度振り向きに必要な横移動は約${guide.need_180_cm}cm`;
    if (guide.effective_vs_need_pct != null) {
      text += `、実効使用域はその${guide.effective_vs_need_pct}%`;
    }
    if (guide.pad_vs_need_pct != null) {
      text += `、パッド全幅は${guide.pad_vs_need_pct}%`;
    }
    text += "（目安。リフト前提なら不足でも問題とは限らない）。";
  } else if (guide.explanation) {
    text += ` ${guide.explanation}。`;
  }
  const dc = pad.day_comparison;
  if (dc) {
    text +=
      ` 日間比較 ${dc.prev_day}→${dc.last_day}: 重心 横${dc.median_x_delta_pct > 0 ? "+" : ""}${dc.median_x_delta_pct}%` +
      ` 縦${dc.median_y_delta_pct > 0 ? "+" : ""}${dc.median_y_delta_pct}%、` +
      `実効幅 ${dc.effective_width_pct_delta > 0 ? "+" : ""}${dc.effective_width_pct_delta}pt、` +
      `端 ${dc.edge_any_share_delta_pct > 0 ? "+" : ""}${dc.edge_any_share_delta_pct}pt。`;
  }
  text += ` ${pad.note || ""}`;
  detail.textContent = text;
}

function renderSummary(summary, aimCategory) {
  $("kpiInline").textContent =
    `ラン: ${summary.run_count ?? 0} ｜ イベント: ${summary.event_count ?? 0} ｜ 命中率: ${summary.hit_rate != null ? summary.hit_rate + "%" : "-"} ｜ 平均TTK: ${summary.avg_ttk_ms != null ? summary.avg_ttk_ms + "ms" : "-"}`;

  const pGrid = $("primaryMetricsGrid");
  const sGrid = $("secondaryMetricsGrid");
  pGrid.innerHTML = "";
  sGrid.innerHTML = "";

  const metrics = summary.metrics || {};
  const entries = Object.entries(metrics);
  if (!entries.length) {
    pGrid.innerHTML = '<div class="muted-text">Raw Input イベントがありません。</div>';
    return;
  }

  const primarySet = new Set(PRIMARY_METRIC_KEYS[aimCategory] || PRIMARY_METRIC_KEYS.clicking);
  entries.forEach(([key, m]) => {
    const isPrimary = primarySet.has(key);
    const card = document.createElement("div");
    card.className = isPrimary ? "metric-card primary-card" : "metric-card";
    const valText = m.mean != null ? `${m.mean}${m.unit}` : "-";
    const sdText = m.sd != null ? `SD ±${m.sd}${m.unit} (n=${m.n})` : "-";
    card.innerHTML = `
      <div class="m-label">${m.label}</div>
      <div class="m-val">${valText}</div>
      <div class="m-sd">${sdText}</div>
    `;
    (isPrimary ? pGrid : sGrid).appendChild(card);
  });
}

function renderGoodVsBad(gvb) {
  const insight = $("factorInsight");
  const tableWrap = $("factorTableWrap");
  if (!gvb || !gvb.ready) {
    insight.textContent = gvb?.message || "比較データが不足しています。";
    tableWrap.innerHTML = "";
    if (cohensChart) cohensChart.destroy();
    return;
  }

  insight.textContent = gvb.top_summary;
  const top = (gvb.ranking || []).slice(0, 9);

  if (cohensChart) cohensChart.destroy();
  cohensChart = new Chart($("cohensChart"), {
    type: "bar",
    data: {
      labels: top.map((r) => (r.low_sample ? `${r.label} (ラン<5)` : r.label)),
      datasets: [
        {
          label: "Cohen's d",
          data: top.map((r) => r.cohens_d),
          backgroundColor: top.map((r) => {
            const alpha = r.low_sample ? 0.35 : 0.78;
            return r.cohens_d >= 0 ? `rgba(52, 211, 153, ${alpha})` : `rgba(251, 113, 133, ${alpha})`;
          }),
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
        y: { grid: { display: false }, ticks: { color: "#e2e8f0" } },
      },
    },
  });

  tableWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>指標</th><th>d</th><th>95% CI</th><th>q値</th><th>好調平均</th><th>不調平均</th><th>ラン (好/不)</th></tr>
      </thead>
      <tbody>
        ${top
          .map(
            (r) => `
          <tr class="${r.low_sample ? "row-muted" : ""}">
            <td>${esc(r.label)}${r.low_sample ? ' <span class="badge badge-warn">参考</span>' : ""}</td>
            <td style="color:${r.cohens_d >= 0 ? "#34d399" : "#fb7185"};font-weight:700">${r.cohens_d > 0 ? "+" : ""}${r.cohens_d}</td>
            <td style="font-size:0.75rem;color:#94a3b8;">${r.ci_low != null && r.ci_high != null ? `[${r.ci_low}, ${r.ci_high}]` : "-"}</td>
            <td style="font-size:0.75rem;">${r.q_value != null ? r.q_value : "-"}</td>
            <td>${r.good_mean}${esc(r.unit)}</td>
            <td>${r.bad_mean}${esc(r.unit)}</td>
            <td>${r.good_n}/${r.bad_n}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderDailyHeatmap(hm) {
  const grid = $("dailyHeatmapGrid");
  const badge = $("heatmapBadge");
  if (!grid) return;
  if (!hm || !hm.ready || !hm.days?.length) {
    grid.innerHTML = '<div class="muted-text">履歴データなし</div>';
    return;
  }
  badge.textContent = `直近${hm.total_days}日間で ${hm.active_days}日練習（クリックで日付絞り込み）`;
  grid.innerHTML = "";
  hm.days.forEach((d) => {
    const cell = document.createElement("div");
    const isSel = selectedDate === d.date;
    cell.className = `hm-cell lvl-${d.level}${isSel ? " selected" : ""}`;
    const relTxt = d.rel_score_pct != null ? ` / 平均比 ${d.rel_score_pct > 0 ? "+" : ""}${d.rel_score_pct}%` : "";
    cell.title = `${d.date}: ${d.run_count}ラン${relTxt}`;
    cell.addEventListener("click", () => {
      if (d.run_count === 0) return;
      selectedDate = selectedDate === d.date ? null : d.date;
      selectedRunId = null;
      loadDashboard();
    });
    grid.appendChild(cell);
  });
}

function renderDirectionBias(bias) {
  $("biasInsight").textContent = bias?.insight || "";
  const sectors = bias?.sectors || [];
  if (radarChart) radarChart.destroy();

  const datasets =
    currentDirOverlay === "good_bad"
      ? [
          {
            label: "好調群 オーバー率 (%)",
            data: sectors.map((s) => s.good_overshoot_pct ?? 0),
            borderColor: "#34d399",
            backgroundColor: "rgba(52, 211, 153, 0.18)",
            pointBackgroundColor: sectors.map((s) => (s.good_overshoot_pct == null ? "#475569" : "#34d399")),
            pointRadius: sectors.map((s) => (s.good_overshoot_pct == null ? 2 : 4)),
          },
          {
            label: "不調群 オーバー率 (%)",
            data: sectors.map((s) => s.bad_overshoot_pct ?? 0),
            borderColor: "#fb7185",
            backgroundColor: "rgba(251, 113, 133, 0.18)",
            pointBackgroundColor: sectors.map((s) => (s.bad_overshoot_pct == null ? "#475569" : "#fb7185")),
            pointRadius: sectors.map((s) => (s.bad_overshoot_pct == null ? 2 : 4)),
          },
        ]
      : [
          {
            label: "オーバー率 (%)",
            data: sectors.map((s) => s.overshoot_rate_pct),
            borderColor: "#fb7185",
            backgroundColor: "rgba(251, 113, 133, 0.2)",
            pointBackgroundColor: sectors.map((s) => (s.insufficient ? "#475569" : "#fb7185")),
            pointRadius: sectors.map((s) => (s.insufficient ? 2.5 : 4)),
            segment: {
              borderDash: (ctx) => {
                const s0 = sectors[ctx.p0DataIndex];
                const s1 = sectors[ctx.p1DataIndex];
                return s0?.insufficient || s1?.insufficient ? [4, 4] : undefined;
              },
            },
          },
          {
            label: "到達時間 (÷10 ms)",
            data: sectors.map((s) => +(s.avg_duration_ms / 10).toFixed(1)),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.14)",
            pointBackgroundColor: sectors.map((s) => (s.insufficient ? "#475569" : "#38bdf8")),
            pointRadius: sectors.map((s) => (s.insufficient ? 2.5 : 4)),
          },
        ];

  radarChart = new Chart($("radarChart"), {
    type: "radar",
    data: {
      labels: sectors.map((s) => (s.insufficient ? `${s.sector}*` : s.sector)),
      datasets,
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          grid: { color: "#263248" },
          angleLines: { color: "#263248" },
          pointLabels: { color: "#e2e8f0", font: { size: 11 } },
          ticks: { display: false },
        },
      },
      plugins: { legend: { labels: { color: "#cbd5e1" } } },
    },
  });

  $("biasTableWrap").innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>方向</th><th>n</th><th>オーバー率</th><th>到達時間</th><th>微調整</th></tr>
      </thead>
      <tbody>
        ${sectors
          .map(
            (s) => `
          <tr class="${s.insufficient ? "row-muted" : ""}">
            <td><strong>${s.sector}</strong>${s.insufficient ? " (n<5)" : ""}</td>
            <td>${s.count}</td>
            <td>${s.overshoot_rate_pct}%</td>
            <td>${s.avg_duration_ms}ms</td>
            <td>${s.avg_micro_ms}ms</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderFatigue(fatigue) {
  const alertsEl = $("leadingAlerts");
  const breakdownEl = $("condBreakdownWrap");
  if (!fatigue || !fatigue.ready) {
    alertsEl.innerHTML = '<div class="muted-text">経過時間データ不足</div>';
    breakdownEl.innerHTML = "";
    if (fatigueChart) fatigueChart.destroy();
    return;
  }

  const leads = fatigue.leading_indicators || [];
  alertsEl.innerHTML = leads
    .slice(0, 3)
    .map((l) => `<div class="alert-item">${l.label}: ${l.first_degrade_bucket}〜 (最大Z: ${l.max_degradation_z})</div>`)
    .join("");

  const buckets = fatigue.buckets || [];
  if (fatigueChart) fatigueChart.destroy();
  fatigueChart = new Chart($("fatigueChart"), {
    type: "line",
    data: {
      labels: buckets.map((b) => b.label),
      datasets: [
        { label: "スコア (Z)", data: buckets.map((b) => b.score_z), borderColor: "#34d399", borderWidth: 2.2, tension: 0.3 },
        { label: "Jerk 悪化(Z)", data: buckets.map((b) => b.metrics.jerk_rms?.degradation_z ?? 0), borderColor: "#fbbf24", borderDash: [5, 4], tension: 0.3 },
        { label: "ブレ 悪化(Z)", data: buckets.map((b) => b.metrics.on_shot_drift_px?.degradation_z ?? 0), borderColor: "#fb7185", tension: 0.3 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
        y: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1" } } },
    },
  });

  const bd = fatigue.condition_breakdown || {};
  const labelMap = { hand_feel: "手の感覚", eye_fatigue: "眼精疲労", warmup: "ウォームアップ", focus_tag: "集中タグ" };
  breakdownEl.innerHTML = Object.entries(labelMap)
    .map(([k, title]) => {
      const rows = bd[k] || [];
      return `
        <div class="cond-box">
          <h3>${title}</h3>
          <table class="data-table">
            <thead><tr><th>値</th><th>スコア</th><th>微調整</th><th>ブレ</th></tr></thead>
            <tbody>
              ${rows.length ? rows.map((r) => `<tr><td>${esc(r.tag_value)}</td><td>${r.avg_score ?? "-"}</td><td>${r.avg_micro_ms ?? "-"}ms</td><td>${r.avg_on_shot_drift_px ?? "-"}px</td></tr>`).join("") : '<tr><td colspan="4" class="muted-text">-</td></tr>'}
            </tbody>
          </table>
        </div>
      `;
    })
    .join("");
}

function renderSettingsComparison(sc) {
  const grid = $("settingsCompareGrid");
  if (!grid) return;
  const sections = [
    { key: "sensitivity", title: "感度（cm/360・DPI）" },
    { key: "fov", title: "FOV" },
    { key: "crosshair", title: "クロスヘア" },
  ];
  grid.innerHTML = sections
    .map((sec) => {
      const rows = (sc && sc[sec.key]) || [];
      return `
        <div class="cond-box">
          <h3>${sec.title}</h3>
          <div class="table-wrap" style="max-height: 200px;">
            <table class="data-table">
              <thead><tr><th>設定</th><th>ラン</th><th>命中率</th><th>平均TTK</th><th>オーバー</th></tr></thead>
              <tbody>
                ${rows.length ? rows.map((r) => `<tr><td><strong>${esc(r.setting)}</strong></td><td>${r.run_count}</td><td>${r.avg_accuracy != null ? r.avg_accuracy + "%" : "-"}</td><td>${r.avg_ttk_ms != null ? r.avg_ttk_ms + "ms" : "-"}</td><td>${r.avg_overshoot_pct != null ? r.avg_overshoot_pct + "%" : "-"}</td></tr>`).join("") : '<tr><td colspan="5" class="muted-text">-</td></tr>'}
              </tbody>
            </table>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderInRunSegments(data) {
  const wrap = $("inRunSegmentsWrap");
  if (!wrap) return;
  if (!data || !data.ready) {
    wrap.innerHTML = '<div class="muted-text">Raw Input イベントが不足しています。</div>';
    return;
  }
  wrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>区間</th><th>イベント数</th><th>直線率</th><th>オーバー率</th><th>微調整</th><th>Jerk</th></tr>
      </thead>
      <tbody>
        ${data.segments
          .map(
            (s) => `
          <tr>
            <td><strong>${s.label}</strong></td>
            <td>${s.event_count}</td>
            <td>${s.path_efficiency ?? "-"}</td>
            <td>${s.overshoot_pct != null ? s.overshoot_pct + "%" : "-"}</td>
            <td>${s.micro_correction_ms != null ? s.micro_correction_ms + "ms" : "-"}</td>
            <td>${s.jerk_rms ?? "-"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderAutoSessionCurve(data) {
  const canvas = $("autoSessionChart");
  const badge = $("autoSessionBadge");
  if (!canvas) return;
  if (autoSessionChart) autoSessionChart.destroy();
  if (!data || !data.ready) {
    badge.textContent = "データ不足";
    return;
  }
  badge.textContent = `自動検出 ${data.session_count}セッション`;
  const bs = data.buckets || [];
  autoSessionChart = new Chart(canvas, {
    type: "line",
    data: {
      labels: bs.map((b) => b.label),
      datasets: [
        {
          label: "過去平均比スコア (%)",
          data: bs.map((b) => b.rel_score_pct),
          borderColor: "#34d399",
          backgroundColor: "rgba(52, 211, 153, 0.14)",
          fill: true,
          tension: 0.25,
          pointRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
        y: { grid: { color: (ctx) => (ctx.tick.value === 0 ? "#64748b" : "#1e293b") }, ticks: { color: "#94a3b8", callback: (v) => `${v > 0 ? "+" : ""}${v}%` } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10 } } },
    },
  });
}

function renderCategoryProfile(data) {
  const canvas = $("categoryProfileChart");
  if (!canvas) return;
  if (categoryProfileChart) categoryProfileChart.destroy();
  if (!data || !data.ready) return;

  const colors = { tracking: "#38bdf8", switching: "#fbbf24", clicking: "#34d399" };
  const datasets = Object.entries(data.categories || {}).map(([key, cat]) => ({
    label: `${cat.label} 命中率 (%)`,
    data: (cat.series || []).map((s) => s.avg_accuracy),
    borderColor: colors[key] || "#94a3b8",
    tension: 0.25,
    spanGaps: true,
    pointRadius: 3.5,
  }));

  categoryProfileChart = new Chart(canvas, {
    type: "line",
    data: { labels: data.periods || [], datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
        y: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8", callback: (v) => `${v}%` } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 12 } } },
    },
  });
}

function renderValorantGap(gap) {
  const wrap = $("valGapTableWrap");
  if (!wrap) return;
  if (!gap || !gap.rows || !gap.rows.length) {
    wrap.innerHTML = '<div class="muted-text">比較データなし</div>';
    return;
  }
  wrap.innerHTML = `
    <table class="data-table">
      <thead><tr><th>指標</th><th>KovaaK's (${gap.trainer_count})</th><th>VALORANT (${gap.valorant_count})</th><th>差</th></tr></thead>
      <tbody>
        ${gap.rows
          .map(
            (r) => `
          <tr>
            <td>${r.label}</td>
            <td>${r.trainer_mean != null ? r.trainer_mean + r.unit : "-"}</td>
            <td>${r.valorant_mean != null ? r.valorant_mean + r.unit : "-"}</td>
            <td>${r.diff != null ? (r.diff > 0 ? "+" : "") + r.diff + r.unit : "-"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function updateValRawOptions(files) {
  const sel = $("valRawSelect");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML = '<option value="">Raw Input ログを選択...</option>';
  files.forEach((f) => {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    sel.appendChild(opt);
  });
  if (files.includes(prev)) sel.value = prev;
}

function renderValorantSyncResult(sync) {
  const kpiEl = $("valSyncKpis");
  const burstSel = $("valBurstSelect");
  const canvas = $("valStopHistChart");
  if (!sync || !sync.ready) {
    kpiEl.innerHTML = '<div class="muted-text">射撃バーストが検出されませんでした。</div>';
    return;
  }
  kpiEl.innerHTML = `
    <div class="mini-kpi-box"><div class="lk-label">走り撃ち率</div><div class="lk-val">${sync.moving_shot_rate_pct}%</div></div>
    <div class="mini-kpi-box"><div class="lk-label">適正停止 (0-150ms)</div><div class="lk-val">${sync.optimal_stop_rate_pct}%</div></div>
    <div class="mini-kpi-box"><div class="lk-label">ストッピング中央値</div><div class="lk-val">${sync.median_stop_to_shot_ms ?? "-"}ms</div></div>
    <div class="mini-kpi-box"><div class="lk-label">即しゃがみ率 (<=150ms)</div><div class="lk-val">${sync.instant_crouch_rate_pct}%</div></div>
  `;

  burstSel.innerHTML = "";
  (sync.bursts || []).forEach((b) => {
    const opt = document.createElement("option");
    opt.value = b.timestamp_ms;
    const tStr = new Date(b.timestamp_ms).toLocaleTimeString("ja-JP");
    opt.textContent = `#${b.burst_index} (${tStr}) 停止差:${b.stop_to_shot_ms ?? "-"}ms / CTRL:${b.shot_to_crouch_ms ?? "-"}ms`;
    burstSel.appendChild(opt);
  });

  if (valStopHistChart) valStopHistChart.destroy();
  const bins = sync.stop_histogram || [];
  valStopHistChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: bins.map((b) => b.label),
      datasets: [
        {
          label: "WASD離し→初弾 バースト数",
          data: bins.map((b) => b.count),
          backgroundColor: bins.map((_, i) => (i === 0 ? "rgba(251, 113, 133, 0.8)" : i <= 3 ? "rgba(52, 211, 153, 0.8)" : "rgba(251, 191, 36, 0.8)")),
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { display: false }, ticks: { color: "#94a3b8", font: { size: 10 } } },
        y: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8", stepSize: 1 } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10 } } },
    },
  });
}

function renderMilestonesList(milestones) {
  const el = $("milestonesList");
  if (!el) return;
  if (!milestones || !milestones.length) {
    el.innerHTML = '<div class="muted-text" style="font-size:0.74rem;">登録済みマイルストーンなし</div>';
    return;
  }
  el.innerHTML = milestones
    .map((m) => {
      const d = new Date(m.date_ms).toISOString().slice(0, 10);
      return `
        <div style="display:flex;justify-content:space-between;align-items:center;background:var(--surface-2);padding:5px 8px;border-radius:6px;font-size:0.76rem;">
          <span><strong>${esc(d)}</strong> [${esc(m.category)}] ${esc(m.label)}</span>
          <button class="btn-icon-xs" data-del-mid="${esc(m.milestone_id)}" title="削除">✕</button>
        </div>
      `;
    })
    .join("");
  el.querySelectorAll("[data-del-mid]").forEach((btn) => {
    btn.addEventListener("click", () => window.deleteMilestone(btn.dataset.delMid));
  });
}

window.deleteMilestone = async function (mid) {
  const res = await fetch(`/api/milestones/${encodeURIComponent(mid)}`, { method: "DELETE" });
  if (res.ok) { await loadDashboard(); showLiveToast("マイルストーンを削除しました"); }
};

// ------------------------------------------------------------------
// Tab 3: Trajectory（3フェーズCanvas・好調ゴースト・速度波形ホバー連動）
// ------------------------------------------------------------------
function renderRecentEvents(events) {
  const tbody = $("recentEventsBody");
  tbody.innerHTML = "";
  const dirFilter = $("trajDirFilter").value;
  const filtered = (events || []).filter((ev) => dirFilter === "ALL" || ev.direction_sector === dirFilter);

  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="muted-text">該当イベントなし</td></tr>';
    return;
  }
  filtered.forEach((ev, idx) => {
    const tr = document.createElement("tr");
    const hitBadge =
      ev.hit === true ? '<span style="color:#34d399">HIT</span>' : ev.hit === false ? '<span style="color:#fb7185">MISS</span>' : "-";
    tr.innerHTML = `
      <td>${ev.direction_sector}</td>
      <td>${ev.path_efficiency}</td>
      <td>${ev.micro_correction_ms}ms</td>
      <td>${ev.on_shot_drift_px}px</td>
      <td>${hitBadge}</td>
    `;
    tr.addEventListener("click", () => loadEventTrajectory(ev.event_id));
    tbody.appendChild(tr);
    if (idx === 0) loadEventTrajectory(ev.event_id);
  });
}

async function loadGhostTrajectories(scenario) {
  const params = new URLSearchParams({ limit: "5" });
  if (scenario && scenario !== "ALL") params.set("scenario", scenario);
  const res = await fetch(`/api/trajectories/ghosts?${params.toString()}`);
  if (res.ok) {
    const data = await res.json();
    currentGhostTrajs = data.ghosts || [];
  } else {
    currentGhostTrajs = [];
  }
}

async function loadEventTrajectory(eventId) {
  const res = await fetch(`/api/events/${encodeURIComponent(eventId)}`);
  if (!res.ok) return;
  currentEventDetail = await res.json();
  hoveredPointIndex = null;
  if ($("chkGhostOverlay").checked) {
    await loadGhostTrajectories(currentEventDetail.scenario);
  }
  renderTrajectoryAndWave(currentEventDetail);
}

function renderTrajectoryAndWave(ev) {
  const pts = ev.trajectory || [];
  drawTrajectoryCanvas(pts, $("chkGhostOverlay").checked ? currentGhostTrajs : [], hoveredPointIndex);
  renderVelocityWave(pts);
  const jerkVal = ev.jerk_rms_deg != null ? `${ev.jerk_rms_deg} deg/s³` : `${ev.jerk_rms}`;
  const dynDrift = ev.on_shot_drift_dynamic != null ? ` / 動的ブレ: <b>${ev.on_shot_drift_dynamic}</b>` : "";
  $("selectedEventMetrics").innerHTML = `
    <strong>${esc(ev.event_id)}</strong>（${esc(ev.scenario)} / ${ev.elapsed_min}分）<br/>
    直線率: <b>${ev.path_efficiency}</b> ｜ オーバー: <b>${ev.overshoot_px}px</b> ｜
    微調整: <b>${ev.micro_correction_ms}ms</b> (往復${ev.reversal_count}) ｜
    Jerk: <b>${jerkVal}</b> ｜ 静的ブレ: <b>${ev.on_shot_drift_px}px</b>${dynDrift} ｜
    確認猶予: <b>${ev.confirm_time_ms}ms</b>
  `;
}

function normalizePointsStartEnd(points) {
  if (points.length < 2) return [];
  const x0 = points[0].x, y0 = points[0].y;
  const x1 = points[points.length - 1].x, y1 = points[points.length - 1].y;
  const dx = x1 - x0, dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  if (dist < 1e-3) return [];
  const ang = Math.atan2(dy, dx);
  const ca = Math.cos(-ang), sa = Math.sin(-ang);
  return points.map((p) => {
    const rx = (p.x - x0) / dist;
    const ry = (p.y - y0) / dist;
    return { ...p, x: rx * ca - ry * sa, y: rx * sa + ry * ca };
  });
}

function drawTrajectoryCanvas(rawPoints, ghosts, highlightIdx) {
  const canvas = $("trajCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // グリッド
  ctx.strokeStyle = "#162033";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  if (!rawPoints.length) return;
  const useGhost = ghosts && ghosts.length > 0;
  const points = useGhost ? normalizePointsStartEnd(rawPoints) : rawPoints;
  if (!points.length) return;

  const allPts = useGhost ? [...points, ...ghosts.flatMap((g) => g.points)] : points;
  const xs = allPts.map((p) => p.x);
  const ys = allPts.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);

  const spanX = Math.max(0.2, maxX - minX);
  const spanY = Math.max(0.2, maxY - minY);
  const pad = 34;
  const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY);
  const offsetX = (w - spanX * scale) / 2 - minX * scale;
  const offsetY = (h - spanY * scale) / 2 - minY * scale;
  const toCanvas = (p) => [p.x * scale + offsetX, p.y * scale + offsetY];

  // 好調ゴースト軌跡（半透明エメラルド）
  if (useGhost) {
    ctx.strokeStyle = "rgba(52, 211, 153, 0.28)";
    ctx.lineWidth = 2;
    ghosts.forEach((g) => {
      if (!g.points || g.points.length < 2) return;
      ctx.beginPath();
      const [gx0, gy0] = toCanvas(g.points[0]);
      ctx.moveTo(gx0, gy0);
      for (let i = 1; i < g.points.length; i++) {
        const [gx, gy] = toCanvas(g.points[i]);
        ctx.lineTo(gx, gy);
      }
      ctx.stroke();
    });
  }

  // 始点→終点の理想直線
  const [sx, sy] = toCanvas(points[0]);
  const [ex, ey] = toCanvas(points[points.length - 1]);
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
  ctx.restore();

  // 3フェーズ軌跡線
  const phaseColor = { ballistic: "#38bdf8", micro: "#fbbf24", confirm: "#fb7185" };
  ctx.lineWidth = 3;
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = toCanvas(points[i - 1]);
    const [x1, y1] = toCanvas(points[i]);
    ctx.strokeStyle = phaseColor[points[i].phase] || "#38bdf8";
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }

  // 始点・終点
  ctx.fillStyle = "#34d399"; ctx.beginPath(); ctx.arc(sx, sy, 5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#fb7185"; ctx.beginPath(); ctx.arc(ex, ey, 6, 0, Math.PI * 2); ctx.fill();

  // 速度波形ホバー連動マーカー
  if (highlightIdx != null && points[highlightIdx]) {
    const [hx, hy] = toCanvas(points[highlightIdx]);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(hx, hy, 8, 0, Math.PI * 2);
    ctx.stroke();
  }
}

function renderVelocityWave(points) {
  const canvas = $("velocityWaveChart");
  if (!canvas) return;
  if (velocityWaveChart) velocityWaveChart.destroy();
  if (!points.length) return;

  const phaseColor = { ballistic: "#38bdf8", micro: "#fbbf24", confirm: "#fb7185" };
  velocityWaveChart = new Chart(canvas, {
    type: "line",
    data: {
      labels: points.map((p) => `${p.t}ms`),
      datasets: [
        {
          label: "速度プロファイル (px/s)",
          data: points.map((p) => p.v),
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.12)",
          fill: true,
          tension: 0.2,
          pointRadius: 2.5,
          pointBackgroundColor: points.map((p) => phaseColor[p.phase] || "#38bdf8"),
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      onHover: (_, elements) => {
        const idx = elements.length ? elements[0].index : null;
        if (idx !== hoveredPointIndex) {
          hoveredPointIndex = idx;
          drawTrajectoryCanvas(
            points,
            $("chkGhostOverlay").checked ? currentGhostTrajs : [],
            hoveredPointIndex
          );
        }
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#94a3b8", maxTicksLimit: 8 } },
        y: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10 } } },
    },
  });
}

// ------------------------------------------------------------------
// Tab 4: HandCam（ライブプレビュー・クリックキャリブレーション・2Dヒートマップ）
// ------------------------------------------------------------------
function updateHandCamStatusUI(st) {
  if (!st) return;
  const badge = $("hcBadge");
  const img = $("hcPreviewImg");
  const ph = $("hcPreviewPlaceholder");
  const liveEl = $("hcLiveMetrics");
  if (!badge) return;

  if (st.running) {
    badge.className = st.recording ? "badge badge-rec" : "badge badge-info";
    badge.textContent = st.recording ? `記録中 (${st.sample_count})` : "ライブ監視中";
    img.classList.remove("hidden");
    ph.classList.add("hidden");
    const wristStr = st.current_wrist_deg != null ? `${st.current_wrist_deg > 0 ? "+" : ""}${st.current_wrist_deg}°` : "-";
    const fusionTag = st.is_predicted
      ? '<span style="color:#fbbf24;font-weight:700">Raw予測補完中</span>'
      : st.fusion_ready
      ? '<span style="color:#34d399">Raw予測学習済</span>'
      : '<span class="muted-text">Raw予測学習中</span>';
    liveEl.innerHTML =
      `現在ゾーン: <strong>${String(st.current_zone || "-").toUpperCase()}</strong>` +
      ` ｜ 手首角: <strong>${wristStr}</strong>` +
      ` ｜ ${fusionTag}` +
      ` ｜ 持ち上げ: <strong>${st.liftoff_count ?? 0}回</strong>` +
      (st.calibrated ? "" : ' ｜ <span style="color:#fbbf24">プレビュー上のマウス位置をクリックしてホーム登録</span>');
  } else {
    badge.className = "badge badge-idle";
    badge.textContent = st.error ? "エラー" : "停止中";
    img.classList.add("hidden");
    ph.classList.remove("hidden");
    liveEl.textContent = st.error || "カメラ停止中（カメラ開始後にプレビュー上でマウス位置をクリックしてホーム登録）";
  }
  if (st.home_radius) {
    $("hcRadiusSlider").value = st.home_radius;
    $("hcRadiusVal").textContent = `${Math.round(st.home_radius * 100)}%`;
  }
}

function startHandCamPreviewLoop() {
  if (hcPreviewTimer) return;
  hcPreviewTimer = setInterval(async () => {
    try {
      const stRes = await fetch("/api/handcam/status");
      if (!stRes.ok) return;
      const st = await stRes.json();
      updateHandCamStatusUI(st);
      if (st.running) {
        $("hcPreviewImg").src = `/api/handcam/snapshot?t=${Date.now()}`;
      }
    } catch (_) {}
  }, 150);
}

function stopHandCamPreviewLoop() {
  if (hcPreviewTimer) {
    clearInterval(hcPreviewTimer);
    hcPreviewTimer = null;
  }
}

function renderHandCamAnalytics(analytics, hcStatus) {
  const badge = $("hcZoneCountBadge");
  const tableWrap = $("hcZoneTableWrap");
  const canvas = $("hcHeatmapCanvas");
  if (!tableWrap || !canvas) return;

  if (!analytics || !analytics.ready) {
    badge.textContent = "0件";
    tableWrap.innerHTML =
      '<div class="muted-text">手元カメラをONにした状態でプレイすると、ホーム内 vs ホーム外（左/右/奥/手前）の命中率・操作指標が自動集計されます。</div>';
    currentHcGrid = null;
    drawHandCamHeatmap(canvas, null, hcStatus);
    renderArmVsWrist(null);
    return;
  }

  badge.textContent = `${analytics.event_count}イベント`;
  tableWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>ゾーン</th><th>回数(割合)</th><th>命中率</th><th>直線率</th><th>オーバー</th><th>ブレ</th><th>Jerk</th><th>手首角</th></tr>
      </thead>
      <tbody>
        ${(analytics.zones || [])
          .map(
            (z) => `
          <tr class="${z.count === 0 ? "row-muted" : ""}">
            <td><strong>${z.label}</strong></td>
            <td>${z.count} (${z.share_pct}%)</td>
            <td>${z.hit_rate_pct != null ? z.hit_rate_pct + "%" : "-"}</td>
            <td>${z.path_efficiency ?? "-"}</td>
            <td>${z.overshoot_pct != null ? z.overshoot_pct + "%" : "-"}</td>
            <td>${z.on_shot_drift_px != null ? z.on_shot_drift_px + "px" : "-"}</td>
            <td>${z.jerk_rms ?? "-"}</td>
            <td>${z.wrist_angle_deg != null ? (z.wrist_angle_deg > 0 ? "+" : "") + z.wrist_angle_deg + "°" : "-"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
  currentHcGrid = analytics.grid;
  drawHandCamHeatmap(canvas, analytics.grid, hcStatus);
  renderArmVsWrist(analytics.arm_vs_wrist);
}

function renderArmVsWrist(aw) {
  const badge = $("armWristSummaryBadge");
  const tableWrap = $("armWristTableWrap");
  const canvas = $("armWristBarChart");
  if (!canvas || !tableWrap) return;
  if (armWristBarChart) armWristBarChart.destroy();

  if (!aw || !aw.ready) {
    badge.textContent = "データ蓄積中";
    tableWrap.innerHTML = '<div class="muted-text">手元カメラ記録付きプレイが溜まると、手首 vs 腕の寄与率とスタイル別成績が表示されます。</div>';
    return;
  }

  badge.textContent = `全体平均：手首 ${aw.avg_wrist_pct}% / 腕 ${aw.avg_arm_pct}%`;
  const dists = aw.by_distance || [];
  armWristBarChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: dists.map((d) => `${d.label} (n=${d.count})`),
      datasets: [
        {
          label: "手首寄与 (%)",
          data: dists.map((d) => d.wrist_pct ?? 0),
          backgroundColor: "rgba(56, 189, 248, 0.85)",
          borderRadius: 4,
        },
        {
          label: "腕寄与 (%)",
          data: dists.map((d) => d.arm_pct ?? 0),
          backgroundColor: "rgba(251, 191, 36, 0.82)",
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { stacked: true, max: 100, grid: { color: "#1e293b" }, ticks: { color: "#94a3b8", callback: (v) => `${v}%` } },
        y: { stacked: true, grid: { display: false }, ticks: { color: "#e2e8f0" } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 12 } } },
    },
  });

  tableWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>スタイル</th><th>回数(割合)</th><th>命中率</th><th>直線率</th><th>オーバー</th><th>微調整</th><th>Jerk</th></tr>
      </thead>
      <tbody>
        ${(aw.styles || [])
          .map(
            (s) => `
          <tr class="${s.count === 0 ? "row-muted" : ""}">
            <td><strong>${s.label}</strong></td>
            <td>${s.count} (${s.share_pct}%)</td>
            <td>${s.hit_rate_pct != null ? s.hit_rate_pct + "%" : "-"}</td>
            <td>${s.path_efficiency ?? "-"}</td>
            <td>${s.overshoot_pct != null ? s.overshoot_pct + "%" : "-"}</td>
            <td>${s.micro_correction_ms != null ? s.micro_correction_ms + "ms" : "-"}</td>
            <td>${s.jerk_rms ?? "-"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

let lastHcPadRect = null;

function computeHeatmapPadRect(canvas, hcStatus) {
  const w = canvas.width, h = canvas.height;
  const padX = 32, padY = 26;
  const availW = w - padX * 2;
  const availH = h - padY * 2;

  const video = $("hcVideo");
  const camAspect =
    video && video.videoWidth > 0 && video.videoHeight > 0
      ? video.videoWidth / video.videoHeight
      : 16 / 9;

  const roi = hcStatus?.pad_roi && hcStatus.pad_roi.length === 4 ? hcStatus.pad_roi : [0, 0, 1, 1];
  const roiW = Math.max(0.05, roi[2] - roi[0]);
  const roiH = Math.max(0.05, roi[3] - roi[1]);
  const rot = ((hcStatus?.orientation_deg || 0) % 360 + 360) % 360;
  const physW = rot === 90 || rot === 270 ? roiH : roiW * camAspect;
  const physH = rot === 90 || rot === 270 ? roiW * camAspect : roiH;
  const padAspect = Math.max(0.35, Math.min(3.0, physW / Math.max(0.05, physH)));

  let pw = availW;
  let ph = pw / padAspect;
  if (ph > availH) {
    ph = availH;
    pw = ph * padAspect;
  }
  const ox = (w - pw) / 2;
  const oy = (h - ph) / 2;
  return { ox, oy, pw, ph, roi, roiW, roiH, rot, camAspect };
}

function drawHandCamHeatmap(canvas, grid, hcStatus) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // マウスパッド選択範囲 (pad_roi) の実縦横比そのままの形で中央配置
  const pr = computeHeatmapPadRect(canvas, hcStatus);
  lastHcPadRect = pr;
  const { ox, oy, pw, ph, roi, roiW, roiH, rot, camAspect } = pr;

  ctx.fillStyle = "#0f172a";
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(ox, oy, pw, ph, 10);
  ctx.fill();
  ctx.stroke();

  // 方向ラベル（パッド枠のすぐ外側）
  ctx.fillStyle = "#64748b";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("奥 (FORWARD)", ox + pw / 2, Math.max(14, oy - 8));
  ctx.fillText("手前 (BACK)", ox + pw / 2, Math.min(h - 6, oy + ph + 16));
  ctx.textAlign = "right";
  ctx.fillText("左", Math.max(16, ox - 8), oy + ph / 2 + 4);
  ctx.textAlign = "left";
  ctx.fillText("右", Math.min(w - 16, ox + pw + 8), oy + ph / 2 + 4);

  if (!grid || !grid.cells || !grid.cells.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("手元カメラ記録付きプレイが溜まると仮想パッド上にマップが表示されます", w / 2, h / 2);
    ctx.textAlign = "left";
    return;
  }

  const cw = pw / grid.w;
  const ch = ph / grid.h;

  // 薄いパッドグリッド線
  ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
  ctx.lineWidth = 1;
  for (let gx = 1; gx < grid.w; gx++) {
    ctx.beginPath(); ctx.moveTo(ox + gx * cw, oy); ctx.lineTo(ox + gx * cw, oy + ph); ctx.stroke();
  }
  for (let gy = 1; gy < grid.h; gy++) {
    ctx.beginPath(); ctx.moveTo(ox, oy + gy * ch); ctx.lineTo(ox + pw, oy + gy * ch); ctx.stroke();
  }

  // セル描画
  grid.cells.forEach((c) => {
    let intensity = 0.5;
    let labelTxt = `${c.count}`;
    if (currentHcMapMode === "hit") {
      intensity = c.hit_rate_pct != null ? 1.0 - c.hit_rate_pct / 100.0 : 0.5;
      labelTxt = c.hit_rate_pct != null ? `${Math.round(c.hit_rate_pct)}%` : `n=${c.count}`;
    } else if (currentHcMapMode === "jerk") {
      intensity = c.jerk_norm;
      labelTxt = `${Math.round(c.jerk_mean)}`;
    } else if (currentHcMapMode === "drift") {
      intensity = c.drift_norm;
      labelTxt = `${c.drift_mean}`;
    } else if (currentHcMapMode === "wrist") {
      intensity = c.wrist_ratio_pct != null ? c.wrist_ratio_pct / 100.0 : 0.5;
      labelTxt = c.wrist_ratio_pct != null ? `${Math.round(c.wrist_ratio_pct)}%` : "-";
    }

    const r = currentHcMapMode === "wrist" ? Math.round(251 - intensity * 195) : Math.round(52 + intensity * 200);
    const g = currentHcMapMode === "wrist" ? Math.round(191 - intensity * 2) : Math.round(211 - intensity * 120);
    const b = currentHcMapMode === "wrist" ? Math.round(36 + intensity * 212) : Math.round(153 - intensity * 90);

    const x0 = ox + c.gx * cw + 1.5;
    const y0 = oy + c.gy * ch + 1.5;
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.55)`;
    ctx.fillRect(x0, y0, cw - 3, ch - 3);

    // 命中率が全体平均より10%以上低い弱点エリアは赤枠強調
    if (currentHcMapMode === "hit" && c.is_weak_spot) {
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = 2;
      ctx.strokeRect(x0, y0, cw - 3, ch - 3);
    }

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(labelTxt, x0 + (cw - 3) / 2, y0 + (ch - 3) / 2 + 3);
    ctx.textAlign = "left";
  });

  // ホームポジション円（pad_roi 正規化 ＋ カメラ向き回転 ＋ 実アスペクト比を反映）
  if (hcStatus) {
    let hx = (hcStatus.home_x - roi[0]) / roiW;
    let hy = (hcStatus.home_y - roi[1]) / roiH;
    if (rot === 180) { hx = 1 - hx; hy = 1 - hy; }
    else if (rot === 90) { const tmp = hx; hx = hy; hy = 1 - tmp; }
    else if (rot === 270) { const tmp = hx; hx = 1 - hy; hy = tmp; }
    const normRx = (rot === 90 || rot === 270) ? (hcStatus.home_radius / roiH) : ((hcStatus.home_radius / camAspect) / roiW);
    const normRy = (rot === 90 || rot === 270) ? ((hcStatus.home_radius / camAspect) / roiW) : (hcStatus.home_radius / roiH);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.9)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(
      ox + hx * pw,
      oy + hy * ph,
      Math.max(4, normRx * pw),
      Math.max(4, normRy * ph),
      0,
      0,
      Math.PI * 2
    );
    ctx.stroke();
    ctx.restore();
  }
}

// ------------------------------------------------------------------
// ライブ自動更新 ＆ トースト
// ------------------------------------------------------------------
function showLiveToast(message) {
  let toast = document.getElementById("liveToast");
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "liveToast";
    toast.className = "live-toast";
    document.body.appendChild(toast);
  }
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.remove("show"), 3200);
}

function startLiveAutoRefresh() {
  setInterval(async () => {
    try {
      const res = await fetch("/api/live-state");
      if (!res.ok) return;
      const st = await res.json();
      updateLoggerUI(st.logger_status);
      updateScannerUI(st.scanner_status);

      const sig = `${st.run_count}:${st.latest_run_ts}:${st.event_count}:${st.latest_event_ts}`;
      if (lastLiveSignature === null) {
        lastLiveSignature = sig;
        return;
      }
      if (sig !== lastLiveSignature) {
        lastLiveSignature = sig;
        selectedRunId = null; // 新規プレイが来たら最新ランへ自動フォーカス
        await loadDashboard();
        showLiveToast(`新規プレイを自動反映（計 ${st.run_count}ラン / ${st.event_count}件）`);
      }
    } catch (_) {}
  }, 3000);
}

// ------------------------------------------------------------------
// 初期化・イベントリスナー登録
// ------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", () => {
  // 3タブ切替
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // 設定ドロワー
  $("btnOpenDrawer").addEventListener("click", openDrawer);
  $("btnCloseDrawer").addEventListener("click", closeDrawer);
  $("drawerBackdrop").addEventListener("click", closeDrawer);

  // クロスフィルタ解除（ラン＆日付）
  $("btnClearRunFilter").addEventListener("click", () => {
    selectedRunId = null;
    selectedDate = null;
    loadDashboard();
  });

  // ピルグループ設定
  ["eyeFatigueGroup", "handFeelGroup", "warmupGroup", "focusTagGroup"].forEach((id) => setupPillGroup(id));
  setupPillGroup("trendModeGroup", (val) => {
    currentTrendMode = val;
    if (currentDashboardData) {
      renderUnifiedTrend(
        currentDashboardData.trend_series,
        currentDashboardData.latest_comparison,
        currentDashboardData.milestones || []
      );
    }
  });
  setupPillGroup("cohensModeGroup", (val) => { currentCohensMode = val; loadDashboard(); });
  setupPillGroup("unitModeGroup", (val) => { currentUnitMode = val; loadDashboard(); });
  setupPillGroup("dirBinsGroup", (val) => { currentDirBins = val; loadDashboard(); });
  setupPillGroup("dirOverlayGroup", (val) => {
    currentDirOverlay = val;
    if (currentDashboardData) renderDirectionBias(currentDashboardData.bias_8dir);
  });
  setupPillGroup("profileGranularityGroup", (val) => { currentProfileGranularity = val; loadDashboard(); });
  setupPillGroup("hcMapModeGroup", (val) => {
    currentHcMapMode = val;
    if (currentDashboardData) renderHandCamAnalytics(currentDashboardData.handcam_analytics, currentDashboardData.handcam_status);
  });

  // Tab 4: HandCam のカメラ操作・ホーム登録・ROM測定は handcam_mp.js (MediaPipe 30fps) が担当

  // ④ 古いRawログのgzip圧縮
  $("btnCompressRaw").addEventListener("click", async () => {
    const btn = $("btnCompressRaw");
    btn.disabled = true;
    try {
      const res = await fetch("/api/maintenance/compress-raw-logs", { method: "POST" });
      if (res.ok) {
        const d = await res.json();
        showLiveToast(`${d.compressed_count}件をgzip圧縮（${d.saved_mb}MB 削減）`);
        await loadDashboard();
      }
    } finally {
      btn.disabled = false;
    }
  });

  // Phase 3: マイルストーン追加
  const msDateEl = $("msDate");
  if (msDateEl && !msDateEl.value) msDateEl.value = new Date().toISOString().slice(0, 10);
  $("btnAddMilestone").addEventListener("click", async () => {
    const label = $("msLabel").value.trim();
    const date_str = $("msDate").value;
    if (!label || !date_str) return alert("日付とラベルを入力してください");
    const res = await fetch("/api/milestones", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ date_str, category: $("msCategory").value, label }),
    });
    if (res.ok) {
      $("msLabel").value = "";
      await loadDashboard();
      showLiveToast("マイルストーンを登録しました");
    }
  });

  // Phase 3: VALORANT 同期ズレ解析 ＆ クリップ抽出
  $("btnAnalyzeValRaw").addEventListener("click", async () => {
    const fname = $("valRawSelect").value;
    if (!fname) return alert("Raw Input ログを選択してください");
    const res = await fetch("/api/valorant/analyze-raw", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        raw_filename: fname,
        save_to_db: $("chkValSaveDb").checked,
      }),
    });
    const d = await res.json();
    if (res.ok) {
      renderValorantSyncResult(d.sync);
      if (d.inserted_events > 0) await loadDashboard();
      showLiveToast(`同期ズレ解析完了（${d.sync.burst_count}バースト）`);
    } else {
      alert(d.detail || "解析失敗");
    }
  });

  $("btnExtractValClip").addEventListener("click", async () => {
    const video_path = $("valVideoPath").value.trim();
    const burst_ts_ms = Number($("valBurstSelect").value);
    if (!video_path || !burst_ts_ms) return alert("録画ファイルパスと対象バーストを選択してください");
    $("valClipStatus").textContent = "前後3秒を抽出中...";
    const res = await fetch("/api/valorant/extract-clip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_path, burst_ts_ms, margin_sec: 3.0 }),
    });
    const d = await res.json();
    if (res.ok) {
      $("valClipStatus").textContent = `保存完了: ${d.clip_path} (${d.start_sec}s〜${d.end_sec}s)`;
      showLiveToast("前後3秒クリップを抽出しました");
    } else {
      $("valClipStatus").textContent = `エラー: ${d.detail || "抽出失敗"}`;
    }
  });

  $("scenarioFilter").addEventListener("change", () => {
    selectedRunId = null;
    loadDashboard();
  });

  // 2D 仮想マウスパッドのセルホバー詳細表示
  $("hcHeatmapCanvas").addEventListener("mousemove", (e) => {
    if (!currentHcGrid || !currentHcGrid.cells?.length) return;
    const canvas = $("hcHeatmapCanvas");
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const pr = lastHcPadRect || { ox: 26, oy: 26, pw: canvas.width - 52, ph: canvas.height - 52 };
    const gx = Math.floor(((x - pr.ox) / pr.pw) * currentHcGrid.w);
    const gy = Math.floor(((y - pr.oy) / pr.ph) * currentHcGrid.h);
    const cell = currentHcGrid.cells.find((c) => c.gx === gx && c.gy === gy);
    const infoEl = $("hcHeatmapHoverInfo");
    if (cell) {
      infoEl.innerHTML =
        `エリア (${gx + 1}, ${gy + 1})：<strong>n=${cell.count}件</strong>` +
        ` ｜ 命中率: <strong>${cell.hit_rate_pct != null ? cell.hit_rate_pct + "%" : "-"}</strong>` +
        ` ｜ Jerk: <strong>${Math.round(cell.jerk_mean)}</strong>` +
        ` ｜ ブレ: <strong>${cell.drift_mean}px</strong>` +
        ` ｜ 手首比率: <strong>${cell.wrist_ratio_pct != null ? cell.wrist_ratio_pct + "%" : "-"}</strong>`;
    }
  });
  $("sessionSelect").addEventListener("change", (e) => syncConditionFormFromSession(e.target.value));
  if ($("hcOrientSelect")) {
    $("hcOrientSelect").addEventListener("change", async (e) => {
      const res = await fetch("/api/handcam/orientation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: e.target.value }),
      });
      if (res.ok) {
        updateHandCamStatusUI(await res.json());
        await loadDashboard();
        showLiveToast("カメラ向き設定を更新しました");
      }
    });
  }
  $("trajDirFilter").addEventListener("change", () => {
    if (currentDashboardData) renderRecentEvents(currentDashboardData.recent_events);
  });
  $("chkGhostOverlay").addEventListener("change", async () => {
    if (currentEventDetail) {
      if ($("chkGhostOverlay").checked) await loadGhostTrajectories(currentEventDetail.scenario);
      renderTrajectoryAndWave(currentEventDetail);
    }
  });

  // 10秒コンディション保存
  $("btnSaveCond").addEventListener("click", async () => {
    const sid = $("sessionSelect").value;
    if (!sid) return;
    const payload = {
      eye_fatigue: Number(getPillValue("eyeFatigueGroup")),
      hand_feel: getPillValue("handFeelGroup"),
      warmup: getPillValue("warmupGroup") === "true",
      focus_tag: getPillValue("focusTagGroup"),
      note: $("condNote").value,
    };
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/tags`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      await loadDashboard();
      showLiveToast("コンディションを保存しました");
    }
  });

  // Phase 1 計測・正規化設定保存
  $("btnSaveAppSettings").addEventListener("click", async () => {
    const triggers = $("cfgFireTriggers").value.split(",").map((s) => s.trim().toUpperCase()).filter(Boolean);
    const payload = {
      fire_triggers: triggers.length ? triggers : ["LMB"],
      default_cm_per_360: Number($("cfgDefaultCm").value) || 40.0,
      default_dpi: Number($("cfgDefaultDpi").value) || 800,
      smoothing_method: $("cfgSmoothing").value,
      evxl_profile_url: $("cfgEvxlUrl").value.trim(),
      pad_width_cm: Number($("cfgPadWidthCm").value) || 0,
      pad_height_cm: Number($("cfgPadHeightCm").value) || 0,
      vrf_dir: $("cfgVrfDir").value.trim(),
      vrf_parser_command: $("cfgVrfParser").value.trim(),
      vrf_subject: $("cfgVrfSubject").value.trim(),
    };
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      showLiveToast("計測・正規化設定を保存しました");
      await loadDashboard();
    } else showLiveToast("設定の保存に失敗しました（形式を確認してください）");
  });

  // .vrf取り込み（外部パーサー別プロセス。時間がかかる場合がある）
  $("btnVrfImport").addEventListener("click", async () => {
    const btn = $("btnVrfImport");
    btn.disabled = true;
    btn.textContent = "取り込み中…";
    try {
      const res = await fetch("/api/vrf/import", { method: "POST" });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        showLiveToast(
          `.vrf取り込み: 新規${data.imported ?? 0} / キャッシュ${data.skipped_cached ?? 0} / 失敗${data.failed ?? 0}` +
          ((data.errors || []).length ? `（${data.errors[0]}）` : "")
        );
      } else {
        showLiveToast(".vrf取り込みに失敗しました");
      }
      await loadDashboard();
    } catch (e) {
      showLiveToast(".vrf取り込みで通信エラーが発生しました");
    } finally {
      btn.disabled = false;
      btn.textContent = ".vrfを取り込む";
    }
  });

  // ロガー制御
  $("btnToggleWatch").addEventListener("click", async () => {
    const st = await (await fetch("/api/logger/status")).json();
    const res = await fetch("/api/logger/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: st.watching ? "stop_watch" : "start_watch" }),
    });
    updateLoggerUI(await res.json());
  });
  $("btnManualRec").addEventListener("click", async () => {
    const st = await (await fetch("/api/logger/status")).json();
    const res = await fetch("/api/logger/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: st.recording ? "stop_manual" : "start_manual", app_name: "kovaaks" }),
    });
    updateLoggerUI(await res.json());
  });

  // Stats スキャナー制御
  $("btnAutoDetectDir").addEventListener("click", async () => {
    const res = await fetch("/api/scanner/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stats_dir: "", auto_detect: true }),
    });
    updateScannerUI(await res.json());
  });
  $("btnSaveDir").addEventListener("click", async () => {
    const res = await fetch("/api/scanner/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stats_dir: $("statsDirInput").value.trim(), auto_detect: false }),
    });
    updateScannerUI(await res.json());
    showLiveToast("Stats フォルダパスを保存しました");
  });
  $("btnScanNow").addEventListener("click", async () => {
    const btn = $("btnScanNow");
    btn.disabled = true; btn.textContent = "スキャン中...";
    try {
      const res = await fetch("/api/scanner/scan", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        if (data.scanner_status) updateScannerUI(data.scanner_status);
        await loadDashboard();
        const scan = data.scan || {};
        if (scan.error_count > 0) {
          showLiveToast(`スキャン完了（エラー ${scan.error_count}件）`);
        } else {
          showLiveToast("Stats フォルダをスキャンしました");
        }
      } else {
        showLiveToast("スキャンに失敗しました");
      }
    } catch (e) {
      showLiveToast("スキャンに失敗しました（サーバーに接続できません）");
    } finally {
      btn.disabled = false; btn.textContent = "今すぐスキャン";
    }
  });
  $("btnToggleAutoScan").addEventListener("click", async () => {
    const st = await (await fetch("/api/scanner/status")).json();
    const res = await fetch("/api/scanner/watch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: !st.watching }),
    });
    if (res.ok) updateScannerUI(await res.json());
  });

  // デモデータ管理
  $("btnSeedDemo").addEventListener("click", async () => {
    const res = await fetch("/api/demo/seed", { method: "POST" });
    if (res.ok) { await loadDashboard(); showLiveToast("デモデータを生成しました"); }
  });
  $("btnClearDemo").addEventListener("click", async () => {
    if (!confirm("デモデータのみ削除しますか？（実データは保持）")) return;
    const res = await fetch("/api/demo/clear", { method: "POST" });
    if (res.ok) { await loadDashboard(); showLiveToast("デモデータを削除しました"); }
  });

  // AIプロンプト＆エクスポート
  let currentPromptTemplate = "full";
  function buildExportQuery() {
    const scenario = $("scenarioFilter").value;
    const params = new URLSearchParams({ dir_bins: currentDirBins, include_raw: "true" });
    if (scenario && scenario !== "ALL") params.set("scenario", scenario);
    return params.toString();
  }
  async function refreshPromptText() {
    const params = new URLSearchParams({ template: currentPromptTemplate, dir_bins: currentDirBins });
    const sc = $("scenarioFilter").value;
    if (sc && sc !== "ALL") params.set("scenario", sc);
    $("promptTextarea").value = "生成中...";
    const res = await fetch(`/api/export/prompt?${params.toString()}`);
    if (res.ok) {
      const d = await res.json();
      $("promptTextarea").value = d.prompt;
      $("promptStatus").textContent = `${d.char_count}文字`;
    }
  }
  $("btnOpenPrompt").addEventListener("click", async () => {
    $("promptModal").classList.remove("hidden");
    await refreshPromptText();
  });
  $("btnClosePrompt").addEventListener("click", () => $("promptModal").classList.add("hidden"));
  setupPillGroup("promptTemplateGroup", async (val) => {
    currentPromptTemplate = val;
    await refreshPromptText();
  });
  $("btnCopyPrompt").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("promptTextarea").value); }
    catch (_) { $("promptTextarea").select(); document.execCommand("copy"); }
    showLiveToast("プロンプトをコピーしました");
  });
  const dlJson = () => { window.location.href = `/api/export/bundle?${buildExportQuery()}`; };
  const dlCsv = () => { window.location.href = `/api/export/events-csv?${buildExportQuery()}`; };
  $("btnDownloadAiJson").addEventListener("click", dlJson);
  $("btnDownloadEventsCsv").addEventListener("click", dlCsv);
  $("btnDrawerJson").addEventListener("click", dlJson);
  $("btnDrawerCsv").addEventListener("click", dlCsv);

  // 手動取込モーダル
  $("btnOpenImport").addEventListener("click", () => { closeDrawer(); $("importModal").classList.remove("hidden"); });
  $("btnCloseImport").addEventListener("click", () => $("importModal").classList.add("hidden"));
  $("importForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("importStatus").textContent = "解析中...";
    const res = await fetch("/api/import/kovaaks", { method: "POST", body: new FormData(e.target) });
    const d = await res.json();
    if (res.ok) {
      $("importStatus").textContent = `完了: ${d.scenario}`;
      await loadDashboard();
      setTimeout(() => $("importModal").classList.add("hidden"), 800);
    } else {
      $("importStatus").textContent = d.detail || "エラー";
    }
  });

  window.addEventListener("handcam:config-updated", () => {
    loadDashboard();
  });

  loadDashboard().then(() => startLiveAutoRefresh());
});
