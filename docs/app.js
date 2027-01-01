/* =========================================================================
   JMA GPV クラウド解析 Android PWA フロントエンド (docs/app.js)
   - GitHub Actions `workflow_dispatch` 起動 & リアルタイム進捗ポーリング
   - `gpv-status` ブランチからのフレーム進捗・Googleドライブ直リンク取得
   - お気に入りセット管理・JST/UTC配信目安計算・PWAインストール連携
   ========================================================================= */

const STORAGE_KEYS = {
  SETTINGS: "jma_gpv_gh_settings_v1",
  FAVORITES: "jma_gpv_favorites_v1",
  LAST_SELECTED: "jma_gpv_selected_scripts_v1",
};

const WORKFLOW_FILE = "run_gpv.yml";
const STATUS_BRANCH = "gpv-status";

const state = {
  catalog: null,
  selectedScripts: new Set(["MSM_Snowfall_JPCZ_forecast.py"]),
  modelFilter: "ALL", // ALL | MSM | GSM | SELECTED
  categoryFilter: "ALL",
  searchQuery: "",
  initMode: "auto", // auto | manual
  initDate: "",
  initUtcHour: 0,
  favorites: [],
  settings: {
    owner: "",
    repo: "",
    branch: "main",
    token: "",
  },
  pollTimer: null,
  notifiedRuns: new Set(),
  deferredInstallPrompt: null,
};

// -------------------------------------------------------------------------
// Utility Helpers
// -------------------------------------------------------------------------
function showToast(msg, durationMs = 3400) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.remove("show"), durationMs);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function autoDetectRepoFromUrl() {
  // https://<owner>.github.io/<repo>/ から owner と repo を自動推定
  const host = window.location.hostname || "";
  const pathParts = (window.location.pathname || "").split("/").filter(Boolean);
  if (host.endsWith(".github.io")) {
    const owner = host.replace(".github.io", "");
    const repo = pathParts[0] || "";
    return { owner, repo };
  }
  return { owner: "", repo: "" };
}

function loadLocalState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEYS.SETTINGS) || "null");
    const detected = autoDetectRepoFromUrl();
    state.settings = {
      owner: saved?.owner || detected.owner || "",
      repo: saved?.repo || detected.repo || "",
      branch: saved?.branch || "main",
      token: saved?.token || "",
    };
  } catch (_) {}

  try {
    const favs = JSON.parse(localStorage.getItem(STORAGE_KEYS.FAVORITES) || "[]");
    if (Array.isArray(favs)) state.favorites = favs;
  } catch (_) {}

  try {
    const lastSel = JSON.parse(localStorage.getItem(STORAGE_KEYS.LAST_SELECTED) || "null");
    if (Array.isArray(lastSel) && lastSel.length > 0) {
      state.selectedScripts = new Set(lastSel);
    }
  } catch (_) {}

  // Default UTC date & latest delivered UTC cycle estimate
  const now = new Date();
  const estMsmTime = new Date(now.getTime() - 3.2 * 3600 * 1000);
  const y = estMsmTime.getUTCFullYear();
  const m = String(estMsmTime.getUTCMonth() + 1).padStart(2, "0");
  const d = String(estMsmTime.getUTCDate()).padStart(2, "0");
  state.initDate = `${y}-${m}-${d}`;
  state.initUtcHour = Math.floor(estMsmTime.getUTCHours() / 3) * 3;
}

function saveSelectedToStorage() {
  try {
    localStorage.setItem(STORAGE_KEYS.LAST_SELECTED, JSON.stringify([...state.selectedScripts]));
  } catch (_) {}
}

function isConfigured() {
  const s = state.settings;
  return Boolean(s.owner && s.repo && s.token);
}

function updateConnectionBadge() {
  const badge = document.getElementById("connBadge");
  if (isConfigured()) {
    badge.className = "conn-pill ok";
    badge.textContent = `✅ ${state.settings.repo}`;
  } else {
    badge.className = "conn-pill warn";
    badge.textContent = "⚙️ 初期設定が必要";
  }
}

// -------------------------------------------------------------------------
// Navigation Tabs
// -------------------------------------------------------------------------
function switchTab(tabId) {
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.getElementById("launchBar").style.display = tabId === "tab-run" ? "block" : "none";

  if (tabId === "tab-runs") {
    refreshRunsAndStatus();
  } else if (tabId === "tab-rish") {
    renderRishScheduleEstimate();
    fetchCloudRishStatus();
  }
}

// -------------------------------------------------------------------------
// Catalog, Presets & Filters Rendering
// -------------------------------------------------------------------------
function renderPresets() {
  const box = document.getElementById("presetContainer");
  if (!state.catalog) return;

  const builtIn = state.catalog.presets || [];
  const allPresets = [
    ...state.favorites.map((f) => ({ ...f, isCustom: true })),
    ...builtIn.map((p) => ({ ...p, isCustom: false })),
  ];

  box.innerHTML = allPresets
    .map((pr, idx) => {
      const isMatch =
        pr.scripts.length === state.selectedScripts.size &&
        pr.scripts.every((s) => state.selectedScripts.has(s));
      const delBtn = pr.isCustom
        ? `<button class="preset-del-btn" data-del-fav="${idx}" title="削除">✕</button>`
        : "";
      return `
        <div class="preset-card ${isMatch ? "selected" : ""}" data-preset-idx="${idx}">
          <div class="preset-name">
            <span>${escapeHtml(pr.name)}</span>
            ${delBtn}
          </div>
          <div class="preset-desc">${escapeHtml(pr.description || `${pr.scripts.length}本のスクリプト`)}</div>
        </div>
      `;
    })
    .join("");

  box.querySelectorAll(".preset-card").forEach((card) => {
    card.addEventListener("click", (e) => {
      if (e.target.closest("[data-del-fav]")) return;
      const p = allPresets[Number(card.dataset.presetIdx)];
      if (!p) return;
      state.selectedScripts = new Set(p.scripts);
      saveSelectedToStorage();
      renderAllRunControls();
      showToast(`「${p.name}」を選択しました (${p.scripts.length}本)`);
    });
  });

  box.querySelectorAll("[data-del-fav]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const favIdx = Number(btn.dataset.delFav);
      state.favorites.splice(favIdx, 1);
      localStorage.setItem(STORAGE_KEYS.FAVORITES, JSON.stringify(state.favorites));
      renderPresets();
      showToast("お気に入りを削除しました");
    });
  });
}

function renderUtcChips() {
  const grid = document.getElementById("utcGrid");
  const hours = [0, 3, 6, 9, 12, 15, 18, 21];
  grid.innerHTML = hours
    .map((hr) => {
      const jst = (hr + 9) % 24;
      const nextDay = hr + 9 >= 24 ? "翌" : "";
      const gsmOk = hr % 6 === 0 ? "MSM/GSM" : "MSMのみ";
      return `
        <div class="utc-chip ${state.initUtcHour === hr ? "active" : ""}" data-utc="${hr}">
          <div class="u-main">${String(hr).padStart(2, "0")} UTC</div>
          <div class="u-sub">${nextDay}${String(jst).padStart(2, "0")}:00 JST</div>
          <div class="u-sub" style="color:${hr % 6 === 0 ? "#7dd3fc" : "#94a3b8"};">${gsmOk}</div>
        </div>
      `;
    })
    .join("");

  grid.querySelectorAll(".utc-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.initUtcHour = Number(chip.dataset.utc);
      renderUtcChips();
      updateInitPreview();
      updateLaunchSummary();
    });
  });
  updateInitPreview();
}

function getManualInitCode10() {
  if (state.initMode !== "manual" || !state.initDate) return "";
  const ymd = state.initDate.replace(/\D/g, "").slice(0, 8);
  if (ymd.length < 8) return "";
  return `${ymd}${String(state.initUtcHour).padStart(2, "0")}`;
}

function updateInitPreview() {
  const el = document.getElementById("initPreviewText");
  const code = getManualInitCode10();
  if (!code) {
    el.textContent = "";
    return;
  }
  const hasGsm = [...state.selectedScripts].some((s) => s.startsWith("GSM_"));
  const gsmWarn =
    hasGsm && state.initUtcHour % 6 !== 0
      ? " ⚠️ GSMは 00/06/12/18 UTC のみ対応のためスキップされます"
      : "";
  el.textContent = `指定コード: ${code} UTC${gsmWarn}`;
}

function renderFilters() {
  if (!state.catalog) return;
  const mBar = document.getElementById("modelFilterBar");
  const models = [
    { id: "ALL", label: `すべて (${state.catalog.total_count})` },
    { id: "MSM", label: `MSM (${state.catalog.msm_count})` },
    { id: "GSM", label: `GSM (${state.catalog.gsm_count})` },
    { id: "SELECTED", label: `選択中 (${state.selectedScripts.size})` },
  ];
  mBar.innerHTML = models
    .map(
      (m) =>
        `<button type="button" class="pill-btn ${state.modelFilter === m.id ? "active" : ""}" data-mfilter="${m.id}">${escapeHtml(m.label)}</button>`
    )
    .join("");
  mBar.querySelectorAll("[data-mfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.modelFilter = btn.dataset.mfilter;
      renderFilters();
      renderScriptList();
    });
  });

  const cBar = document.getElementById("categoryFilterBar");
  const cats = ["ALL", ...(state.catalog.categories || [])];
  cBar.innerHTML = cats
    .map(
      (c) =>
        `<button type="button" class="pill-btn ${state.categoryFilter === c ? "active" : ""}" data-cfilter="${escapeHtml(c)}">${c === "ALL" ? "全カテゴリ" : escapeHtml(c)}</button>`
    )
    .join("");
  cBar.querySelectorAll("[data-cfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.categoryFilter = btn.dataset.cfilter;
      renderFilters();
      renderScriptList();
    });
  });
}

function getFilteredScripts() {
  if (!state.catalog) return [];
  const q = state.searchQuery.trim().toLowerCase();
  return state.catalog.scripts.filter((s) => {
    if (state.modelFilter === "MSM" && s.model !== "MSM") return false;
    if (state.modelFilter === "GSM" && s.model !== "GSM") return false;
    if (state.modelFilter === "SELECTED" && !state.selectedScripts.has(s.filename)) return false;
    if (state.categoryFilter !== "ALL" && s.category !== state.categoryFilter) return false;
    if (q && !s.search_text.includes(q)) return false;
    return true;
  });
}

function renderScriptList() {
  const listEl = document.getElementById("scriptList");
  const items = getFilteredScripts();

  if (items.length === 0) {
    listEl.innerHTML = `<div style="padding:18px;text-align:center;color:var(--text-secondary);font-size:13px;">該当するスクリプトがありません</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((s) => {
      const checked = state.selectedScripts.has(s.filename);
      const modelClass = s.model === "GSM" ? "badge-gsm" : "badge-msm";
      const paramBadge =
        s.params && s.params.length > 0
          ? `<span class="badge badge-param">地点/温位指定可</span>`
          : "";
      return `
        <div class="script-item ${checked ? "checked" : ""}" data-script="${escapeHtml(s.filename)}">
          <div class="chk-box">✓</div>
          <div class="script-body">
            <div class="script-top">
              <span class="badge ${modelClass}">${s.model}</span>
              <span class="badge badge-cat">${escapeHtml(s.category)}</span>
              ${paramBadge}
            </div>
            <div class="script-title">${escapeHtml(s.title)}</div>
            <div class="script-file">${escapeHtml(s.filename)}</div>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll(".script-item").forEach((row) => {
    row.addEventListener("click", () => {
      const fn = row.dataset.script;
      if (state.selectedScripts.has(fn)) {
        state.selectedScripts.delete(fn);
      } else {
        state.selectedScripts.add(fn);
      }
      saveSelectedToStorage();
      renderAllRunControls();
    });
  });
}

function updateDynamicExtraParams() {
  if (!state.catalog) return;
  const byName = new Map(state.catalog.scripts.map((s) => [s.filename, s]));
  const needed = new Set();
  for (const fn of state.selectedScripts) {
    const info = byName.get(fn);
    if (info?.params) {
      info.params.forEach((p) => needed.add(p));
    }
  }

  const card = document.getElementById("extraParamsCard");
  const needLat = needed.has("lat");
  const needLon = needed.has("lon");
  const needTheta = needed.has("theta");
  const needLevel = needed.has("level_hpa");

  if (!needLat && !needLon && !needTheta && !needLevel) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  document.getElementById("latLonSection").style.display = needLat || needLon ? "block" : "none";
  document.getElementById("latFieldWrap").style.display = needLat ? "block" : "none";
  document.getElementById("lonFieldWrap").style.display = needLon ? "block" : "none";
  document.getElementById("thetaSection").style.display = needTheta ? "block" : "none";
  document.getElementById("levelSection").style.display = needLevel ? "block" : "none";
}

function updateLaunchSummary() {
  const cnt = state.selectedScripts.size;
  document.getElementById("selectedCountLabel").textContent = String(cnt);
  document.getElementById("btnLaunchCloud").disabled = cnt === 0;

  const initTxt = state.initMode === "auto" ? "最新自動" : `${getManualInitCode10()}UTC`;
  const maxH = document.getElementById("maxHoursSelect").value;
  const ftTxt = maxH ? `FT${maxH}まで` : "全期間";
  document.getElementById("selectedModeSummary").textContent = `${initTxt} / ${ftTxt} / MP4+全PNG保存`;
}

function renderAllRunControls() {
  renderPresets();
  renderFilters();
  renderScriptList();
  updateDynamicExtraParams();
  updateInitPreview();
  updateLaunchSummary();
}

// -------------------------------------------------------------------------
// GitHub REST API Communication
// -------------------------------------------------------------------------
function ghHeaders() {
  return {
    Authorization: `Bearer ${state.settings.token}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
  };
}

async function ghFetch(path, options = {}) {
  const { owner, repo } = state.settings;
  const url = `https://api.github.com/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}${path}`;
  const resp = await fetch(url, {
    ...options,
    headers: {
      ...ghHeaders(),
      ...(options.headers || {}),
    },
  });
  return resp;
}

async function fetchStatusBranchJson(filePath) {
  if (!isConfigured()) return null;
  try {
    const resp = await ghFetch(`/contents/${filePath}?ref=${encodeURIComponent(STATUS_BRANCH)}&_=${Date.now()}`);
    if (!resp.ok) return null;
    const data = await resp.json();
    if (!data.content) return null;
    const binary = atob(data.content.replace(/\s/g, ""));
    const bytes = Uint8Array.from(binary, (ch) => ch.charCodeAt(0));
    const decoded = new TextDecoder("utf-8").decode(bytes);
    return JSON.parse(decoded);
  } catch (_) {
    return null;
  }
}

async function triggerCloudJob({ rishCheckOnly = false } = {}) {
  if (!isConfigured()) {
    showToast("先に「設定」タブで GitHub トークンを設定してください");
    switchTab("tab-settings");
    return;
  }

  if (!rishCheckOnly && state.selectedScripts.size === 0) {
    showToast("実行するスクリプトを1つ以上選択してください");
    return;
  }

  const btn = document.getElementById("btnLaunchCloud");
  const origLabel = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = "⏳ クラウド起動中...";

  try {
    const inputs = {
      scripts: rishCheckOnly ? "" : [...state.selectedScripts].join(","),
      init_time: state.initMode === "manual" ? getManualInitCode10() : "",
      max_hours: document.getElementById("maxHoursSelect").value || "",
      lat: document.getElementById("latInput").value.trim(),
      lon: document.getElementById("lonInput").value.trim(),
      theta: document.getElementById("thetaInput").value.trim(),
      level_hpa: document.getElementById("levelHpaSelect").value || "",
      rish_check_only: rishCheckOnly ? "true" : "false",
    };

    const resp = await ghFetch(`/actions/workflows/${WORKFLOW_FILE}/dispatches`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ref: state.settings.branch || "main",
        inputs,
      }),
    });

    if (resp.status === 204) {
      showToast(
        rishCheckOnly
          ? "📡 RISH配信状況チェックを開始しました"
          : `🚀 クラウド実行を開始しました！ (${state.selectedScripts.size}本)`
      );
      if ("Notification" in window && Notification.permission === "default") {
        Notification.requestPermission().catch(() => {});
      }
      switchTab("tab-runs");
      setTimeout(refreshRunsAndStatus, 2200);
    } else {
      const errTxt = await resp.text();
      showToast(`❌ 起動エラー (HTTP ${resp.status}): ${errTxt.slice(0, 90)}`, 5000);
    }
  } catch (err) {
    showToast(`❌ 通信エラー: ${err.message}`, 5000);
  } finally {
    btn.disabled = state.selectedScripts.size === 0;
    btn.innerHTML = origLabel;
  }
}

// -------------------------------------------------------------------------
// Live Progress & Google Drive History Rendering
// -------------------------------------------------------------------------
function formatJstTime(isoStr) {
  if (!isoStr) return "-";
  const d = new Date(isoStr);
  return d.toLocaleString("ja-JP", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

async function refreshRunsAndStatus() {
  const box = document.getElementById("runsContainer");
  if (!isConfigured()) {
    box.innerHTML = `<div style="padding:16px;text-align:center;color:var(--text-secondary);">「⚙️ 設定」タブで GitHub リポジトリとトークンを設定すると実行履歴が表示されます。</div>`;
    return;
  }

  try {
    const [runsResp, historyIndex] = await Promise.all([
      ghFetch(`/actions/workflows/${WORKFLOW_FILE}/runs?per_page=10&_=${Date.now()}`),
      fetchStatusBranchJson("index.json"),
    ]);

    if (!runsResp.ok) {
      box.innerHTML = `<div style="color:#fca5a5;font-size:13px;">GitHub API 取得エラー (HTTP ${runsResp.status})。設定タブでトークン権限を確認してください。</div>`;
      return;
    }

    const runsData = await runsResp.json();
    const ghRuns = runsData.workflow_runs || [];
    const historyMap = new Map(
      ((historyIndex && historyIndex.runs) || []).map((r) => [String(r.run_id), r])
    );

    // 実行中ジョブがあれば詳細進捗 (`runs/<id>.json`) も取得
    const activeRuns = ghRuns.filter((r) => r.status !== "completed");
    document.getElementById("runningDot").classList.toggle("visible", activeRuns.length > 0);

    const liveMap = new Map();
    await Promise.all(
      activeRuns.slice(0, 2).map(async (r) => {
        const live = await fetchStatusBranchJson(`runs/${r.id}.json`);
        if (live) liveMap.set(String(r.id), live);
      })
    );

    // 完了通知判定
    for (const r of ghRuns.slice(0, 3)) {
      const idStr = String(r.id);
      if (r.status === "completed" && state.notifiedRuns.has(`watching_${idStr}`)) {
        state.notifiedRuns.delete(`watching_${idStr}`);
        const ok = r.conclusion === "success";
        showToast(ok ? "✅ クラウド解析＆Googleドライブ保存が完了しました！" : "⚠️ ジョブが終了しました");
        if (navigator.vibrate) navigator.vibrate([120, 60, 120]);
        if ("Notification" in window && Notification.permission === "granted") {
          try {
            if ("serviceWorker" in navigator) {
              navigator.serviceWorker.ready
                .then((reg) =>
                  reg.showNotification("JMA GPV クラウド解析完了", {
                    body: ok
                      ? "MP4動画と全PNG画像のGoogleドライブ保存が完了しました。"
                      : "実行ログを確認してください。",
                    icon: "./icons/icon-192.png",
                  })
                )
                .catch(() => {});
            } else {
              new Notification("JMA GPV クラウド解析完了", {
                body: ok
                  ? "MP4動画と全PNG画像のGoogleドライブ保存が完了しました。"
                  : "実行ログを確認してください。",
                icon: "./icons/icon-192.png",
              });
            }
          } catch (_) {}
        }
      } else if (r.status !== "completed") {
        state.notifiedRuns.add(`watching_${idStr}`);
      }
    }

    if (ghRuns.length === 0) {
      box.innerHTML = `<div style="padding:18px;text-align:center;color:var(--text-secondary);">まだ実行履歴がありません。「🚀 解析実行」から開始してください。</div>`;
      return;
    }

    box.innerHTML = ghRuns
      .map((run) => {
        const idStr = String(run.id);
        const detail = liveMap.get(idStr) || historyMap.get(idStr);
        const isRunning = run.status !== "completed";
        const isSuccess = run.status === "completed" && run.conclusion === "success";

        let badgeHtml = "";
        if (isRunning) {
          badgeHtml = `<span class="badge badge-msm">⏳ ${run.status === "queued" ? "起動待機中" : "クラウド実行中"}</span>`;
        } else if (isSuccess) {
          badgeHtml = `<span class="badge" style="background:rgba(34,197,94,0.2);color:#86efac;">✅ 保存完了</span>`;
        } else {
          badgeHtml = `<span class="badge" style="background:rgba(239,68,68,0.2);color:#fca5a5;">❌ ${escapeHtml(run.conclusion || "終了")}</span>`;
        }

        // 進捗バー計算
        let progressHtml = "";
        if (isRunning) {
          let pct = run.status === "queued" ? 8 : 20;
          let msg =
            run.status === "queued"
              ? "GitHub クラウドマシン割り当て中..."
              : "気象ライブラリ準備・GRIB2取得中...";
          if (detail) {
            msg = detail.current_message || msg;
            const totS = Math.max(detail.total_scripts || 1, 1);
            const idxS = Math.max((detail.current_index || 1) - 1, 0);
            const frameFrac =
              detail.total_frames > 0
                ? Math.min(detail.done_frames / detail.total_frames, 1)
                : 0.25;
            pct = Math.min(96, Math.round(((idxS + frameFrac) / totS) * 100));
          }
          progressHtml = `
            <div style="font-size:12px;color:#bae6fd;margin-top:6px;">${escapeHtml(msg)}</div>
            <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
          `;
        }

        // Google ドライブ直結ボタン群
        let driveHtml = "";
        if (detail && Array.isArray(detail.results) && detail.results.length > 0) {
          const folderLinks = (detail.drive_run_folder_urls || [])
            .map(
              (u) =>
                `<a href="${escapeHtml(u)}" target="_blank" rel="noopener" class="btn-drive">📁 Googleドライブ保存フォルダを開く</a>`
            )
            .join("");

          const itemRows = detail.results
            .map((res) => {
              const mp4Btn = res.drive_mp4_url
                ? `<a href="${escapeHtml(res.drive_mp4_url)}" target="_blank" rel="noopener" class="btn-secondary" style="padding:5px 9px;font-size:11.5px;">🎬 MP4動画</a>`
                : "";
              const pngBtn = res.drive_frames_url
                ? `<a href="${escapeHtml(res.drive_frames_url)}" target="_blank" rel="noopener" class="btn-secondary" style="padding:5px 9px;font-size:11.5px;">🖼️ 個別PNG (${res.frame_count || 0}枚)</a>`
                : "";
              const stIcon = res.success ? "✅" : res.skipped ? "⏭️" : "❌";
              const errLine =
                !res.success && res.error
                  ? `<div style="font-size:11px;color:#fca5a5;margin-top:3px;">${escapeHtml(res.error)}</div>`
                  : "";
              return `
                <div style="margin-top:7px;padding-top:7px;border-top:1px solid rgba(36,59,99,0.6);">
                  <div style="font-size:12px;font-weight:600;">${stIcon} ${escapeHtml(res.script)}</div>
                  <div style="font-size:11px;color:var(--text-secondary);">初期時刻: ${escapeHtml(res.base_time_str || "自動")} / ${res.frame_count || 0}フレーム (${res.elapsed_sec || 0}秒)</div>
                  ${errLine}
                  <div class="drive-links-wrap">${mp4Btn}${pngBtn}</div>
                </div>
              `;
            })
            .join("");

          driveHtml = `<div class="drive-links-wrap">${folderLinks}</div>${itemRows}`;
        }

        const cancelBtn = isRunning
          ? `<button type="button" class="btn-secondary" data-cancel-run="${run.id}" style="padding:5px 9px;font-size:11px;color:#fca5a5;">停止</button>`
          : "";

        return `
          <div class="run-card ${isRunning ? "running" : ""}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
              <div>
                ${badgeHtml}
                <span style="font-size:11.5px;color:var(--text-secondary);margin-left:6px;">${formatJstTime(run.created_at)}</span>
              </div>
              <div style="display:flex;gap:6px;align-items:center;">
                ${cancelBtn}
                <a href="${escapeHtml(run.html_url)}" target="_blank" rel="noopener" class="btn-secondary" style="padding:5px 9px;font-size:11px;">ログ ↗</a>
              </div>
            </div>
            ${progressHtml}
            ${driveHtml}
          </div>
        `;
      })
      .join("");

    box.querySelectorAll("[data-cancel-run]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rid = btn.dataset.cancelRun;
        await ghFetch(`/actions/runs/${rid}/cancel`, { method: "POST" });
        showToast("キャンセル要求を送信しました");
        setTimeout(refreshRunsAndStatus, 2000);
      });
    });

    // 実行中ジョブがある間は 10 秒おきに自動更新
    clearTimeout(state.pollTimer);
    if (activeRuns.length > 0) {
      state.pollTimer = setTimeout(refreshRunsAndStatus, 10000);
    }
  } catch (err) {
    box.innerHTML = `<div style="color:#fca5a5;font-size:13px;">通信エラー: ${escapeHtml(err.message)}</div>`;
  }
}

// -------------------------------------------------------------------------
// RISH Delivery Schedule & Cloud Check Tab
// -------------------------------------------------------------------------
function renderRishScheduleEstimate() {
  const box = document.getElementById("rishScheduleBox");
  const now = new Date();
  const rows = [];

  for (let i = 0; i < 8; i++) {
    const baseMs =
      Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate(), Math.floor(now.getUTCHours() / 3) * 3) -
      i * 3 * 3600 * 1000;
    const dt = new Date(baseMs);
    const hr = dt.getUTCHours();
    const ageHours = (now.getTime() - baseMs) / (3600 * 1000);
    const ymd = `${dt.getUTCFullYear()}${String(dt.getUTCMonth() + 1).padStart(2, "0")}${String(dt.getUTCDate()).padStart(2, "0")}`;
    const code = `${ymd}${String(hr).padStart(2, "0")}`;
    const jstDt = new Date(baseMs + 9 * 3600 * 1000);
    const jstStr = `${String(jstDt.getUTCMonth() + 1).padStart(2, "0")}/${String(jstDt.getUTCDate()).padStart(2, "0")} ${String(jstDt.getUTCHours()).padStart(2, "0")}:00 JST`;

    const msmReady = ageHours >= 3.0 ? "✅ 配信済目安" : ageHours >= 2.3 ? "⏳ 配信中" : "未配信";
    let gsmReady = "—";
    if (hr % 6 === 0) {
      const needH = hr === 0 || hr === 12 ? 7.3 : 4.5;
      gsmReady = ageHours >= needH ? "✅ 全件済目安" : ageHours >= 3.8 ? "⏳ 前半配信中" : "未配信";
    }

    rows.push(`
      <tr>
        <td><b>${String(hr).padStart(2, "0")} UTC</b><br/><span style="font-size:10.5px;color:var(--text-secondary);">${jstStr}</span></td>
        <td>${msmReady}</td>
        <td>${gsmReady}</td>
        <td><button type="button" class="btn-secondary" data-use-init="${code}" style="padding:4px 8px;font-size:11px;">選択</button></td>
      </tr>
    `);
  }

  box.innerHTML = `
    <table class="rish-table">
      <thead><tr><th>初期時刻</th><th>MSM</th><th>GSM</th><th>操作</th></tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  `;

  box.querySelectorAll("[data-use-init]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.dataset.useInit;
      state.initMode = "manual";
      state.initDate = `${code.slice(0, 4)}-${code.slice(4, 6)}-${code.slice(6, 8)}`;
      state.initUtcHour = Number(code.slice(8, 10));
      document.getElementById("initDateInput").value = state.initDate;
      document.getElementById("modeAutoBtn").classList.remove("active");
      document.getElementById("modeManualBtn").classList.add("active");
      document.getElementById("manualTimePanel").style.display = "block";
      renderUtcChips();
      updateLaunchSummary();
      switchTab("tab-run");
      showToast(`初期時刻 ${code} UTC をセットしました`);
    });
  });
}

async function fetchCloudRishStatus() {
  const box = document.getElementById("rishCloudBox");
  const data = await fetchStatusBranchJson("rish_latest.json");
  if (!data || !Array.isArray(data.cycles) || data.cycles.length === 0) {
    return;
  }
  const rows = data.cycles
    .map(
      (c) => `
      <tr>
        <td><b>${String(c.utc_hour).padStart(2, "0")} UTC</b> (${escapeHtml(c.jst_label)})</td>
        <td>${c.msm_count}/${c.msm_expected}件 ${c.msm_max_fh != null ? `(FT${c.msm_max_fh})` : ""}</td>
        <td>${c.gsm_applicable ? `${c.gsm_count}/${c.gsm_expected}件` : "—"}</td>
      </tr>
    `
    )
    .join("");
  box.innerHTML = `
    <div style="margin-bottom:6px;color:#bae6fd;">
      対象日: <b>${escapeHtml(data.date_str)}</b> (確認日時: ${formatJstTime(data.checked_at)})<br/>
      最新MSM: <b>${escapeHtml(data.latest_msm_init || "-")}</b> / 最新GSM: <b>${escapeHtml(data.latest_gsm_init || "-")}</b>
    </div>
    <table class="rish-table">
      <thead><tr><th>初期時刻</th><th>MSM実ファイル</th><th>GSM実ファイル</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

// -------------------------------------------------------------------------
// Initialization & Event Listeners
// -------------------------------------------------------------------------
async function initApp() {
  loadLocalState();
  updateConnectionBadge();

  // Populate settings inputs
  document.getElementById("ghOwnerInput").value = state.settings.owner;
  document.getElementById("ghRepoInput").value = state.settings.repo;
  document.getElementById("ghBranchInput").value = state.settings.branch;
  document.getElementById("ghTokenInput").value = state.settings.token;
  document.getElementById("initDateInput").value = state.initDate;

  // Load catalog.json
  try {
    const res = await fetch("./catalog.json");
    state.catalog = await res.json();
  } catch (err) {
    showToast(`カタログ読込エラー: ${err.message}`);
  }

  // Populate city presets
  if (state.catalog?.cities) {
    const citySel = document.getElementById("cityPresetSelect");
    citySel.innerHTML = state.catalog.cities
      .map(
        (c, idx) => `<option value="${idx}">${escapeHtml(c.name)}</option>`
      )
      .join("");
    citySel.addEventListener("change", () => {
      const c = state.catalog.cities[Number(citySel.value)];
      if (c) {
        document.getElementById("latInput").value = c.lat;
        document.getElementById("lonInput").value = c.lon;
      }
    });
  }

  renderUtcChips();
  renderAllRunControls();

  // Tab navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("connBadge").addEventListener("click", () => switchTab("tab-settings"));

  // Init time mode toggle
  document.getElementById("modeAutoBtn").addEventListener("click", () => {
    state.initMode = "auto";
    document.getElementById("modeAutoBtn").classList.add("active");
    document.getElementById("modeManualBtn").classList.remove("active");
    document.getElementById("manualTimePanel").style.display = "none";
    updateLaunchSummary();
  });
  document.getElementById("modeManualBtn").addEventListener("click", () => {
    state.initMode = "manual";
    document.getElementById("modeManualBtn").classList.add("active");
    document.getElementById("modeAutoBtn").classList.remove("active");
    document.getElementById("manualTimePanel").style.display = "block";
    renderUtcChips();
    updateLaunchSummary();
  });
  document.getElementById("initDateInput").addEventListener("change", (e) => {
    state.initDate = e.target.value;
    updateInitPreview();
    updateLaunchSummary();
  });
  document.getElementById("maxHoursSelect").addEventListener("change", updateLaunchSummary);

  // Search & bulk select
  document.getElementById("searchInput").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderScriptList();
  });
  document.getElementById("btnSelectVisible").addEventListener("click", () => {
    getFilteredScripts().forEach((s) => state.selectedScripts.add(s.filename));
    saveSelectedToStorage();
    renderAllRunControls();
  });
  document.getElementById("btnClearAll").addEventListener("click", () => {
    state.selectedScripts.clear();
    saveSelectedToStorage();
    renderAllRunControls();
  });

  // Save custom favorite preset
  document.getElementById("btnSaveFavorite").addEventListener("click", () => {
    if (state.selectedScripts.size === 0) {
      showToast("先にスクリプトを選択してください");
      return;
    }
    const name = window.prompt("お気に入りセットの名前を入力してください:", `マイセット (${state.selectedScripts.size}本)`);
    if (!name || !name.trim()) return;
    state.favorites.unshift({
      name: `⭐ ${name.trim()}`,
      description: `${state.selectedScripts.size}本 (${[...state.selectedScripts].slice(0, 2).join(", ")}${state.selectedScripts.size > 2 ? "..." : ""})`,
      scripts: [...state.selectedScripts],
    });
    localStorage.setItem(STORAGE_KEYS.FAVORITES, JSON.stringify(state.favorites));
    renderPresets();
    showToast("お気に入りに保存しました！");
  });

  // Launch & refresh buttons
  document.getElementById("btnLaunchCloud").addEventListener("click", () => triggerCloudJob({ rishCheckOnly: false }));
  document.getElementById("btnRefreshRuns").addEventListener("click", refreshRunsAndStatus);
  document.getElementById("btnTriggerRishCheck").addEventListener("click", () => triggerCloudJob({ rishCheckOnly: true }));

  // Settings save & test connection
  document.getElementById("toggleShowToken").addEventListener("change", (e) => {
    document.getElementById("ghTokenInput").type = e.target.checked ? "text" : "password";
  });

  document.getElementById("btnSaveSettings").addEventListener("click", async () => {
    const owner = document.getElementById("ghOwnerInput").value.trim();
    const repo = document.getElementById("ghRepoInput").value.trim();
    const branch = document.getElementById("ghBranchInput").value.trim() || "main";
    const token = document.getElementById("ghTokenInput").value.trim();
    const msgEl = document.getElementById("settingsStatusMsg");

    if (!owner || !repo || !token) {
      msgEl.innerHTML = `<span style="color:#fca5a5;">⚠️ ユーザー名・リポジトリ名・トークンをすべて入力してください。</span>`;
      return;
    }

    state.settings = { owner, repo, branch, token };
    localStorage.setItem(STORAGE_KEYS.SETTINGS, JSON.stringify(state.settings));
    updateConnectionBadge();
    msgEl.innerHTML = `<span style="color:#bae6fd;">⏳ GitHub ワークフローへの接続を確認中...</span>`;

    try {
      const resp = await ghFetch(`/actions/workflows/${WORKFLOW_FILE}`);
      if (resp.ok) {
        msgEl.innerHTML = `<span style="color:#86efac;">✅ 接続成功！スマホからクラウド実行できる状態です。</span>`;
        showToast("✅ GitHub 連携設定を保存しました！");
      } else {
        msgEl.innerHTML = `<span style="color:#fde047;">⚠️ 保存しましたが確認時に HTTP ${resp.status} が返りました。リポジトリ名・トークン権限 (Actions: Read and write)・GitHubへのPush完了を確認してください。</span>`;
      }
    } catch (err) {
      msgEl.innerHTML = `<span style="color:#fca5a5;">❌ 通信エラー: ${escapeHtml(err.message)}</span>`;
    }
  });

  // Android PWA Install prompt
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    document.getElementById("installPwaCard").style.display = "block";
  });

  document.getElementById("btnInstallPwa").addEventListener("click", async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    await state.deferredInstallPrompt.userChoice;
    state.deferredInstallPrompt = null;
    document.getElementById("installPwaCard").style.display = "none";
  });

  // Register Service Worker
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
}

document.addEventListener("DOMContentLoaded", initApp);
