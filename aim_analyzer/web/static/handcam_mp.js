// AIM Insight Lab — MediaPipe Hand Landmarker (GPU / 30fps) 手元ホームポジション追跡
import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17],
];

const DETECT_FPS = 30;
const STORAGE_KEY = "aim_hc_mp_config_v1";
const $ = (id) => document.getElementById(id);

let handLandmarker = null;
let stream = null;
let running = false;
let detectTimer = null;
let mirrored = false;

let homeX = 0.5;
let homeY = 0.55;
let homeRadius = 0.14;
let padRoi = null; // [x1, y1, x2, y2] (カメラ正規化座標 0..1)
let padRoiMode = false;
let dragStart = null;
let dragCurrent = null;
let orientationMode = "auto"; // "auto" | "0" | "90" | "180" | "270"
let orientationDeg = 0;
let wristZeroDeg = null;
let lastLandmarks = null;
let lastTrackPoint = null;
let lastTrackTs = 0;
let frameTimes = [];

// サーバー送信バッファ（0.5秒ごとに30fpsサンプルを一括送信）
let ingestBuf = [];
let ingestTimer = null;
let radiusSaveTimer = null;
let totalSent = 0;

/** 人差し指の付け根 (lm[5]) と中指の付け根 (lm[9]) の中点を追跡ポイントとして返す */
function getTrackingPoint(lm) {
  return {
    x: (lm[5].x + lm[9].x) * 0.5,
    y: (lm[5].y + lm[9].y) * 0.5,
  };
}

/** 手首 (lm[0]) → 追跡ポイント の向きからカメラ回転角 (0/90/180/270°) を自動判別 */
function inferOrientationFromHand(lm, tp) {
  const dx = tp.x - lm[0].x;
  const dy = tp.y - lm[0].y;
  if (Math.hypot(dx, dy) < 0.02) return orientationDeg;
  if (Math.abs(dy) >= Math.abs(dx)) {
    return dy < 0 ? 0 : 180;
  }
  return dx > 0 ? 270 : 90;
}

/** カメラ正規化座標 (px, py) をプレイヤー視点（上が奥）へ回転補正 */
function rotateToPlayerView(px, py, deg) {
  const rot = ((deg % 360) + 360) % 360;
  if (rot === 180) return [1 - px, 1 - py];
  if (rot === 90) return [py, 1 - px];
  if (rot === 270) return [1 - py, px];
  return [px, py];
}

/** 角度差を -180..+180° に正規化 */
function normalizeAngleDiff(deg) {
  let d = ((deg + 180) % 360 + 360) % 360 - 180;
  return d;
}

/** 手首 (lm[0]) → 追跡ポイント の角度からホーム基準の相対手首角を算出 */
function computeWristAngleDeg(lm, tp) {
  const rawDeg = (Math.atan2(tp.y - lm[0].y, tp.x - lm[0].x) * 180) / Math.PI;
  if (wristZeroDeg === null) {
    wristZeroDeg = rawDeg;
  }
  return +normalizeAngleDiff(rawDeg - wristZeroDeg).toFixed(1);
}

function getVideoAspect() {
  const video = $("hcVideo");
  if (video && video.videoWidth > 0 && video.videoHeight > 0) {
    return video.videoWidth / video.videoHeight;
  }
  return 16 / 9;
}

function classifyZone(x, y) {
  const [vx, vy] = rotateToPlayerView(x, y, orientationDeg);
  const [vhx, vhy] = rotateToPlayerView(homeX, homeY, orientationDeg);
  // 画面上の真円（短辺基準）と一致するよう、映像アスペクト比を反映して物理距離で判定
  const aspect = getVideoAspect();
  const rot = ((orientationDeg % 360) + 360) % 360;
  const scaleX = (rot === 90 || rot === 270) ? 1.0 : aspect;
  const scaleY = (rot === 90 || rot === 270) ? aspect : 1.0;
  const dx = (vx - vhx) * scaleX;
  const dy = (vy - vhy) * scaleY;
  const dist = Math.hypot(dx, dy);
  const r = Math.max(0.02, homeRadius);
  const offset = +(dist / r).toFixed(3);
  if (offset <= 1.0) return { zone: "home", offset, inHome: true };
  if (Math.abs(dx) >= Math.abs(dy)) {
    return { zone: dx > 0 ? "right" : "left", offset, inHome: false };
  }
  return { zone: dy < 0 ? "forward" : "back", offset, inHome: false };
}

function saveLocalConfig() {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        homeX,
        homeY,
        homeRadius,
        padRoi,
        orientationMode,
        orientationDeg,
      })
    );
  } catch (_) {}
}

function notifyConfigUpdated() {
  window.dispatchEvent(new CustomEvent("handcam:config-updated"));
}

function applyConfigToUI(showSavedLabel = false) {
  const slider = $("hcRadiusSlider");
  const valEl = $("hcRadiusVal");
  if (slider) slider.value = String(homeRadius);
  if (valEl) valEl.textContent = `${Math.round(homeRadius * 100)}%`;

  const sel = $("hcOrientSelect");
  if (sel) sel.value = orientationMode;

  if (showSavedLabel && $("hcHomeStatus")) {
    $("hcHomeStatus").textContent =
      `ホーム復元済 (${Math.round(homeX * 100)}%, ${Math.round(homeY * 100)}%) / 半径 ${Math.round(homeRadius * 100)}%`;
  }
}

async function restoreSavedConfig() {
  // 1) localStorage から即時復元
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const c = JSON.parse(raw);
      if (typeof c.homeX === "number") homeX = c.homeX;
      if (typeof c.homeY === "number") homeY = c.homeY;
      if (typeof c.homeRadius === "number") homeRadius = c.homeRadius;
      if (Array.isArray(c.padRoi) && c.padRoi.length === 4) padRoi = c.padRoi;
      if (typeof c.orientationMode === "string") orientationMode = c.orientationMode;
      if (typeof c.orientationDeg === "number") orientationDeg = c.orientationDeg;
    }
  } catch (_) {}

  // 2) サーバー保存設定 (/api/handcam/status) で上書き同期
  try {
    const res = await fetch("/api/handcam/status");
    if (res.ok) {
      const st = await res.json();
      if (typeof st.home_x === "number") homeX = st.home_x;
      if (typeof st.home_y === "number") homeY = st.home_y;
      if (typeof st.home_radius === "number") homeRadius = st.home_radius;
      padRoi = Array.isArray(st.pad_roi) && st.pad_roi.length === 4 ? st.pad_roi : null;
      if (typeof st.orientation_deg === "number") orientationDeg = st.orientation_deg;
      orientationMode = st.orientation_auto === false ? String(orientationDeg) : "auto";
      saveLocalConfig();
      applyConfigToUI(Boolean(st.calibrated));
      return;
    }
  } catch (_) {}

  applyConfigToUI(false);
}

function drawOverlay(lm, zoneInfo) {
  const canvas = $("hcOverlayCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const toX = (nx) => (mirrored ? (1 - nx) * w : nx * w);
  const toY = (ny) => ny * h;

  // マウスパッド範囲（padRoi：2Dマップにそのまま対応するエリア）
  const activeRect = (dragStart && dragCurrent)
    ? [
        Math.min(dragStart.x, dragCurrent.x),
        Math.min(dragStart.y, dragCurrent.y),
        Math.max(dragStart.x, dragCurrent.x),
        Math.max(dragStart.y, dragCurrent.y),
      ]
    : padRoi;
  if (activeRect && activeRect.length === 4) {
    const rx1 = toX(activeRect[0]), rx2 = toX(activeRect[2]);
    const ry1 = toY(activeRect[1]), ry2 = toY(activeRect[3]);
    const xMin = Math.min(rx1, rx2), yMin = Math.min(ry1, ry2);
    const rw = Math.abs(rx2 - rx1), rh = Math.abs(ry2 - ry1);
    ctx.save();
    ctx.strokeStyle = dragStart ? "#fbbf24" : "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.setLineDash(dragStart ? [6, 4] : []);
    ctx.strokeRect(xMin, yMin, rw, rh);
    if (dragStart) {
      ctx.fillStyle = "rgba(251, 191, 36, 0.14)";
      ctx.fillRect(xMin, yMin, rw, rh);
    }
    ctx.fillStyle = dragStart ? "#fbbf24" : "#38bdf8";
    ctx.font = "bold 12px Consolas, monospace";
    ctx.fillText("PAD AREA (2D MAP)", xMin + 6, Math.max(16, yMin + 16));
    ctx.restore();
  }

  // ホームポジション円
  const hx = toX(homeX), hy = toY(homeY);
  const hr = homeRadius * Math.min(w, h);
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(hx, hy, hr, 0, Math.PI * 2);
  ctx.stroke();

  if (!lm) {
    // モニター裏などで一時的に未検出の間（最大1.5秒）は直前位置を点線で保持表示
    if (lastTrackPoint && performance.now() - lastTrackTs <= 1500) {
      const lx = toX(lastTrackPoint.x), ly = toY(lastTrackPoint.y);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.lineTo(lx, ly);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(lx, ly, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    ctx.fillStyle = "rgba(11, 17, 32, 0.78)";
    ctx.fillRect(10, 14, 230, 26);
    ctx.fillStyle = "#fbbf24";
    ctx.font = "13px Consolas, monospace";
    ctx.fillText(`OCCLUDED (Raw補完対象) [${orientationDeg}°]`, 16, 32);
    return;
  }

  // 21点骨格ライン
  ctx.lineWidth = 2;
  ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
  HAND_CONNECTIONS.forEach(([a, b]) => {
    ctx.beginPath();
    ctx.moveTo(toX(lm[a].x), toY(lm[a].y));
    ctx.lineTo(toX(lm[b].x), toY(lm[b].y));
    ctx.stroke();
  });
  lm.forEach((p) => {
    ctx.beginPath();
    ctx.arc(toX(p.x), toY(p.y), 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "#38bdf8";
    ctx.fill();
  });

  // 追跡ポイント：人差し指付け根 (lm[5]) と中指付け根 (lm[9]) の中点
  const tp = getTrackingPoint(lm);
  const cx = toX(tp.x), cy = toY(tp.y);

  // ホーム中心 → 追跡ポイント
  ctx.strokeStyle = zoneInfo.inHome ? "#34d399" : "#fb7185";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(hx, hy);
  ctx.lineTo(cx, cy);
  ctx.stroke();

  // 黄点（追跡ポイント）を描画
  ctx.beginPath();
  ctx.arc(cx, cy, 6, 0, Math.PI * 2);
  ctx.fillStyle = "#fbbf24";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#0b1120";
  ctx.stroke();

  // 左上ステータスラベル
  const label = `${zoneInfo.zone.toUpperCase()} (${zoneInfo.offset}) [${orientationDeg}°]`;
  ctx.fillStyle = "rgba(11, 17, 32, 0.78)";
  ctx.fillRect(10, 14, 216, 26);
  ctx.fillStyle = zoneInfo.inHome ? "#34d399" : "#fb7185";
  ctx.font = "14px Consolas, monospace";
  ctx.fillText(label, 16, 32);
}

async function flushIngestBuffer() {
  if (!ingestBuf.length) return;
  const batch = ingestBuf;
  ingestBuf = [];
  try {
    const res = await fetch("/api/handcam/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        samples: batch,
        orientation_deg: orientationDeg,
      }),
    });
    if (res.ok) {
      const d = await res.json();
      totalSent += d.saved || 0;
    }
  } catch (_) {}
}

function scheduleNextTick() {
  if (!running) return;
  detectTimer = setTimeout(detectTick, 1000 / DETECT_FPS);
}

function detectTick() {
  if (!running) return;
  scheduleNextTick();

  const video = $("hcVideo");
  if (!video || video.readyState < 2 || !handLandmarker) return;

  const nowPerf = performance.now();
  frameTimes.push(nowPerf);
  while (frameTimes.length > 30) frameTimes.shift();
  const fps = frameTimes.length >= 2
    ? Math.round((frameTimes.length - 1) * 1000 / Math.max(1, frameTimes[frameTimes.length - 1] - frameTimes[0]))
    : DETECT_FPS;

  const result = handLandmarker.detectForVideo(video, nowPerf);
  const nowEpoch = Date.now();

  if (result.landmarks && result.landmarks.length > 0) {
    const lm = result.landmarks[0];
    lastLandmarks = lm;

    // 人差し指付け根 (lm[5]) と中指付け根 (lm[9]) の中点を追跡点として採用
    const tp = getTrackingPoint(lm);
    if (orientationMode === "auto") {
      orientationDeg = inferOrientationFromHand(lm, tp);
    }

    const cx = +tp.x.toFixed(4);
    const cy = +tp.y.toFixed(4);
    lastTrackPoint = { x: cx, y: cy };
    lastTrackTs = nowPerf;
    const wx = +lm[0].x.toFixed(4);
    const wy = +lm[0].y.toFixed(4);
    const wristDeg = computeWristAngleDeg(lm, tp);
    const zInfo = classifyZone(cx, cy);

    drawOverlay(lm, zInfo);

    $("hcBadge").className = "badge badge-rec";
    $("hcBadge").textContent = `30fps 追跡中 (${fps}fps)`;
    $("hcLiveMetrics").innerHTML =
      `現在ゾーン: <strong>${zInfo.zone.toUpperCase()}</strong>` +
      ` ｜ ホーム比オフセット: <strong>${zInfo.offset}</strong>` +
      ` ｜ 手首角: <strong>${wristDeg > 0 ? "+" : ""}${wristDeg}°</strong>` +
      ` ｜ 向き: <strong>${orientationDeg}°</strong>` +
      ` ｜ 記録サンプル: <strong>${totalSent.toLocaleString()}</strong>`;

    ingestBuf.push({
      t: nowEpoch,
      detected: true,
      x: cx,
      y: cy,
      wx,
      wy,
      wrist_deg: wristDeg,
      home_x: homeX,
      home_y: homeY,
      home_radius: homeRadius,
      offset: zInfo.offset,
      zone: zInfo.zone,
      in_home: zInfo.inHome,
    });
  } else {
    lastLandmarks = null;
    drawOverlay(null, { zone: "lost", offset: 0, inHome: false });
    $("hcBadge").className = "badge badge-warn";
    $("hcBadge").textContent = `手未検出 (${fps}fps / Raw補完待機)`;
  }
}

async function listBrowserCameras() {
  const sel = $("hcDeviceSelect");
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter((d) => d.kind === "videoinput");
    sel.innerHTML = "";
    if (!cams.length) {
      sel.innerHTML = '<option value="">カメラ未検出</option>';
      return;
    }
    cams.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${idx}`;
      sel.appendChild(opt);
    });
  } catch (_) {}
}

async function startMediaPipeCam() {
  const btn = $("btnHcStart");
  btn.disabled = true;
  btn.textContent = "読込中...";
  try {
    const deviceId = $("hcDeviceSelect").value;
    const constraints = {
      video: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
      audio: false,
    };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    await listBrowserCameras();

    const video = $("hcVideo");
    video.srcObject = stream;
    await video.play();

    if (!handLandmarker) {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    }

    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    const overlay = $("hcOverlayCanvas");
    overlay.width = vw;
    overlay.height = vh;
    const wrap = $("hcPreviewWrap");
    if (wrap) wrap.style.aspectRatio = `${vw} / ${vh}`;

    $("hcPreviewPlaceholder").classList.add("hidden");
    video.classList.remove("hidden");
    overlay.classList.remove("hidden");

    running = true;
    totalSent = 0;
    scheduleNextTick();
    if (ingestTimer) clearInterval(ingestTimer);
    ingestTimer = setInterval(flushIngestBuffer, 500);
  } catch (err) {
    $("hcLiveMetrics").textContent = `カメラ／MediaPipe起動エラー: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "カメラ開始 (30fps)";
  }
}

function stopMediaPipeCam() {
  running = false;
  if (detectTimer) clearTimeout(detectTimer);
  if (ingestTimer) clearInterval(ingestTimer);
  flushIngestBuffer();
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  $("hcVideo").classList.add("hidden");
  $("hcOverlayCanvas").classList.add("hidden");
  $("hcPreviewPlaceholder").classList.remove("hidden");
  $("hcBadge").className = "badge badge-idle";
  $("hcBadge").textContent = "停止中";
}

async function saveHomePosition(nx, ny) {
  homeX = Math.max(0.05, Math.min(0.95, nx));
  homeY = Math.max(0.05, Math.min(0.95, ny));
  wristZeroDeg = null; // 次フレームの手首角を0°基準に再設定
  saveLocalConfig();

  const video = $("hcVideo");
  if (video && video.videoWidth) {
    const tmp = document.createElement("canvas");
    tmp.width = 480;
    tmp.height = Math.max(180, Math.round((480 * video.videoHeight) / video.videoWidth));
    tmp.getContext("2d").drawImage(video, 0, 0, tmp.width, tmp.height);
    const dataUrl = tmp.toDataURL("image/jpeg", 0.8);
    await fetch("/api/handcam/save-ref", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        data_url: dataUrl,
        home_x: homeX,
        home_y: homeY,
        home_radius: homeRadius,
        orientation_deg: orientationDeg,
      }),
    });
  } else {
    await fetch("/api/handcam/calibrate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        norm_x: homeX,
        norm_y: homeY,
        home_radius: homeRadius,
      }),
    });
  }
}

function scheduleRadiusSave() {
  saveLocalConfig();
  if (radiusSaveTimer) clearTimeout(radiusSaveTimer);
  radiusSaveTimer = setTimeout(async () => {
    try {
      await fetch("/api/handcam/radius", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ home_radius: homeRadius }),
      });
      notifyConfigUpdated();
    } catch (_) {}
  }, 250);
}

async function savePadRoi(rect) {
  padRoi = rect && rect.length === 4 ? rect : null;
  saveLocalConfig();
  try {
    await fetch("/api/handcam/pad-roi", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rect: padRoi || [] }),
    });
    notifyConfigUpdated();
  } catch (_) {}
}

function getNormalizedPointer(e) {
  const rect = $("hcOverlayCanvas").getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  let nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  if (mirrored) nx = 1 - nx;
  return { x: nx, y: ny };
}

function setPadRoiMode(enabled) {
  padRoiMode = enabled;
  dragStart = null;
  dragCurrent = null;
  const btn = $("btnHcPadRoiMode");
  const wrap = $("hcPreviewWrap");
  if (btn) {
    btn.className = enabled ? "btn btn-primary btn-sm" : "btn btn-secondary btn-sm";
    btn.textContent = enabled ? "ドラッグでパッド範囲指定中..." : "パッド範囲を選択";
  }
  if (wrap) {
    wrap.style.cursor = enabled ? "crosshair" : "pointer";
  }
}

window.addEventListener("DOMContentLoaded", () => {
  if (!$("btnHcStart")) return;
  listBrowserCameras();
  restoreSavedConfig();

  $("btnHcDetect").addEventListener("click", listBrowserCameras);
  $("btnHcStart").addEventListener("click", startMediaPipeCam);
  $("btnHcStop").addEventListener("click", stopMediaPipeCam);

  $("btnHcMirror")?.addEventListener("click", () => {
    mirrored = !mirrored;
    $("hcVideo").style.transform = mirrored ? "scaleX(-1)" : "none";
    $("btnHcMirror").textContent = mirrored ? "左右反転: ON" : "左右反転: OFF";
  });

  $("hcOrientSelect")?.addEventListener("change", (e) => {
    orientationMode = e.target.value || "auto";
    if (orientationMode !== "auto") {
      orientationDeg = Number(orientationMode) || 0;
    }
    saveLocalConfig();
  });

  $("btnHcSetHomeHere")?.addEventListener("click", async () => {
    if (!lastLandmarks) {
      $("hcHomeStatus").textContent = "手が検出されていません。カメラに手を映してから押してください。";
      return;
    }
    const tp = getTrackingPoint(lastLandmarks);
    await saveHomePosition(tp.x, tp.y);
    notifyConfigUpdated();
    $("hcHomeStatus").textContent =
      `ホーム自動保存済 (${Math.round(homeX * 100)}%, ${Math.round(homeY * 100)}%)`;
  });

  $("btnHcPadRoiMode")?.addEventListener("click", () => {
    setPadRoiMode(!padRoiMode);
    if (padRoiMode) {
      $("hcHomeStatus").textContent = "プレビュー上でマウスパッドの左上→右下をドラッグして選択してください";
    }
  });

  $("btnHcPadRoiReset")?.addEventListener("click", async () => {
    setPadRoiMode(false);
    await savePadRoi(null);
    $("hcHomeStatus").textContent = "パッド範囲をリセットしました（カメラ全体を表示）";
  });

  const previewWrap = $("hcPreviewWrap");
  previewWrap?.addEventListener("mousedown", (e) => {
    if (!running || !padRoiMode) return;
    const pt = getNormalizedPointer(e);
    if (!pt) return;
    e.preventDefault();
    dragStart = pt;
    dragCurrent = pt;
  });

  window.addEventListener("mousemove", (e) => {
    if (!padRoiMode || !dragStart) return;
    const pt = getNormalizedPointer(e);
    if (pt) dragCurrent = pt;
  });

  window.addEventListener("mouseup", async () => {
    if (!padRoiMode || !dragStart || !dragCurrent) return;
    const x1 = Math.min(dragStart.x, dragCurrent.x);
    const y1 = Math.min(dragStart.y, dragCurrent.y);
    const x2 = Math.max(dragStart.x, dragCurrent.x);
    const y2 = Math.max(dragStart.y, dragCurrent.y);
    dragStart = null;
    dragCurrent = null;
    if (x2 - x1 >= 0.08 && y2 - y1 >= 0.08) {
      await savePadRoi([+x1.toFixed(4), +y1.toFixed(4), +x2.toFixed(4), +y2.toFixed(4)]);
      setPadRoiMode(false);
      $("hcHomeStatus").textContent =
        `パッド範囲を保存しました（2Dマップへ反映済）`;
    } else {
      $("hcHomeStatus").textContent = "範囲が小さすぎます。マウスパッド全体を大きくドラッグしてください。";
    }
  });

  previewWrap?.addEventListener("click", async (e) => {
    if (!running || padRoiMode) return;
    const pt = getNormalizedPointer(e);
    if (!pt) return;
    await saveHomePosition(pt.x, pt.y);
    notifyConfigUpdated();
    $("hcHomeStatus").textContent =
      `ホーム自動保存済 (${Math.round(homeX * 100)}%, ${Math.round(homeY * 100)}%)`;
  });

  $("hcRadiusSlider")?.addEventListener("input", (e) => {
    homeRadius = Number(e.target.value) || 0.14;
    $("hcRadiusVal").textContent = `${Math.round(homeRadius * 100)}%`;
    scheduleRadiusSave();
  });
});
