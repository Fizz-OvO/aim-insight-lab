"""FastAPI バックエンド＆REST APIサーバー"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from aim_analyzer.analysis.factor_finder import (
    compute_8dir_bias,
    compute_fatigue_leading_indicators,
    compute_good_vs_bad_factors,
    compute_summary_metrics,
)
from aim_analyzer.analysis.handcam_analysis import compute_handcam_analytics
from aim_analyzer.analysis.insights import (
    CATEGORY_LABELS,
    classify_aim_category,
    compute_daily_diagnosis,
    compute_latest_run_comparison,
    compute_next_play_advice,
    compute_settings_comparison,
)
from aim_analyzer.analysis.benchmark import compute_benchmarks, load_benchmark_tables
from aim_analyzer.analysis.pad_usage import compute_pad_usage
from aim_analyzer.analysis.progress import compute_progress
from aim_analyzer.analysis.sensitivity_candidates import compute_sensitivity_candidates
from aim_analyzer.analysis.vrf import (
    build_parser_argv,
    compute_vrf,
    import_vrf_folder,
    is_valid_subject,
)
from aim_analyzer.analysis.prompt_builder import build_ai_coaching_prompt
from aim_analyzer.analysis.metrics import build_unified_events
from aim_analyzer.analysis.phase3 import (
    compute_auto_session_curve,
    compute_category_skill_profile,
    compute_daily_heatmap,
    compute_in_run_segments,
    compute_trainer_vs_valorant_gap,
)
from aim_analyzer.config import DATA_DIR, RAW_LOG_DIR, ensure_data_dirs
from aim_analyzer.db import AimDatabase
from aim_analyzer.logger.handcam import (
    HANDCAM_LOG_DIR,
    HANDCAM_REF_IMAGE,
    HandCamTracker,
    list_available_cameras,
)
from aim_analyzer.logger.process_watcher import ProcessAutoRecorder
from aim_analyzer.logger.raw_io import compress_old_raw_logs, load_raw_jsonl
from aim_analyzer.models import ConditionTags, SessionRecord
from aim_analyzer.parsers.kovaaks import match_raw_log_to_run, parse_kovaaks_csv
from aim_analyzer.parsers.kovaaks_scanner import KovaaksFolderWatcher
from aim_analyzer.parsers.valorant_video import (
    analyze_valorant_key_sync,
    extract_burst_clip,
    inspect_valorant_video,
)
from aim_analyzer.settings import detect_kovaaks_stats_dir, load_settings, save_settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _masked_settings() -> dict[str, Any]:
    """API返却用設定。vrf_subject は平文で返さず設定済みフラグだけにする。"""
    data = dict(load_settings())
    data["vrf_subject_configured"] = is_valid_subject(data.get("vrf_subject"))
    data["vrf_subject"] = ""
    return data

app = FastAPI(
    title="AIM自己分析＆好調要因特定ツール",
    version="0.3.0",
)

_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_\-]")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-]")
APP_SESSION_TOKEN = secrets.token_urlsafe(32)


def _compute_static_asset_version() -> str:
    """静的ファイル内容から非秘密のキャッシュバスター（SHA-256先頭8桁）を算出する。"""
    h = hashlib.sha256()
    for name in ("styles.css", "app.js", "handcam_mp.js"):
        p = STATIC_DIR / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:8]


APP_ASSET_VERSION = _compute_static_asset_version()

MAX_CSV_UPLOAD_BYTES = 20 * 1024 * 1024       # 20 MB
MAX_RAW_UPLOAD_BYTES = 100 * 1024 * 1024      # 100 MB
MAX_HANDCAM_SAMPLES_PER_REQ = 500
MAX_HANDCAM_REF_URL_BYTES = 2 * 1024 * 1024   # 2 MB
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024         # 2 MB
MAX_IMPORT_BODY_BYTES = 125 * 1024 * 1024     # 125 MB
MAX_REF_BODY_BYTES = 3 * 1024 * 1024          # 3 MB


class _PayloadTooLargeError(Exception):
    pass


def _max_body_bytes_for_path(path: str) -> int:
    if path == "/api/import/kovaaks":
        return MAX_IMPORT_BODY_BYTES
    if path == "/api/handcam/save-ref":
        return MAX_REF_BODY_BYTES
    return MAX_JSON_BODY_BYTES


def _save_upload_with_limit(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    """アップロードファイルを上限サイズ以内で安全に書き出す。超過時は413を送出。"""
    written = 0
    with dest.open("wb") as f:
        while True:
            chunk = upload.file.read(65536)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"アップロードサイズが上限（{max_bytes // (1024 * 1024)}MB）を超えています",
                )
            f.write(chunk)
    return written


def _extract_hostname(host_or_url: str, is_url: bool = False) -> str:
    if is_url:
        return (urlparse(host_or_url).hostname or "").lower()
    h = host_or_url.strip().lower()
    if h.startswith("["):
        return h.split("]", 1)[0].lstrip("[")
    return h.split(":", 1)[0]


def _safe_id(val: str, default: str = "unknown") -> str:
    cleaned = _SAFE_ID_RE.sub("_", (val or "").strip())[:80]
    return cleaned or default


def _safe_filename(name: Optional[str], default: str) -> str:
    base = Path(name or "").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base)[:120].lstrip(".")
    return cleaned or default


def _ensure_within_dir(target: Path, base_dir: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise HTTPException(status_code=400, detail="許可されていないファイルパスです")
    return resolved_target


@app.middleware("http")
async def _local_security_middleware(request: Request, call_next):
    """ローカル専用サーバーの DNS Rebinding / CSRF / 起動時トークン / 受信前容量上限ミドルウェア。"""
    host_header = request.headers.get("host", "").strip()
    if not host_header or _extract_hostname(host_header) not in _ALLOWED_LOCAL_HOSTS:
        return JSONResponse(status_code=403, content={"detail": "Forbidden host"})

    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")
        if origin and _extract_hostname(origin, is_url=True) not in _ALLOWED_LOCAL_HOSTS:
            return JSONResponse(status_code=403, content={"detail": "Forbidden origin"})
        if not origin and referer and _extract_hostname(referer, is_url=True) not in _ALLOWED_LOCAL_HOSTS:
            return JSONResponse(status_code=403, content={"detail": "Forbidden referer"})
        req_token = request.headers.get("x-aim-token", "")
        if not req_token or not secrets.compare_digest(req_token, APP_SESSION_TOKEN):
            return JSONResponse(status_code=403, content={"detail": "Invalid or missing X-AIM-Token"})

        # パース・スプール前のボディサイズ上限チェック（Content-Length + ストリーム累計）
        max_bytes = _max_body_bytes_for_path(request.url.path)
        cl_header = request.headers.get("content-length")
        if cl_header is not None:
            try:
                if int(cl_header) > max_bytes:
                    return JSONResponse(status_code=413, content={"detail": "Payload too large"})
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})

        orig_receive = request._receive
        received_bytes = 0
        too_large = False

        async def _limited_receive():
            nonlocal received_bytes, too_large
            msg = await orig_receive()
            if msg.get("type") == "http.request":
                body = msg.get("body") or b""
                received_bytes += len(body)
                if received_bytes > max_bytes:
                    too_large = True
                    raise _PayloadTooLargeError()
            return msg

        request._receive = _limited_receive
    else:
        too_large = False

    try:
        response = await call_next(request)
    except _PayloadTooLargeError:
        return JSONResponse(status_code=413, content={"detail": "Payload too large"})
    if too_large:
        return JSONResponse(status_code=413, content={"detail": "Payload too large"})
    return response

db = AimDatabase()
handcam = HandCamTracker()


def _on_recorder_status(state: str, sid: Optional[str]) -> None:
    """Raw Input の自動記録開始／停止に合わせて手元カメラ記録も連動させる。"""
    if state == "recording" and sid and handcam.is_running:
        handcam.start_recording(sid)
    elif state == "idle" and handcam.is_recording:
        handcam.stop_recording()


def _on_raw_event(rec: dict[str, Any]) -> None:
    """Raw Input のマウス移動をリアルタイムで手元カメラの予測補完へ転送する。"""
    if rec.get("type") == "move" and handcam.is_running:
        handcam.feed_raw_delta(rec.get("dx", 0), rec.get("dy", 0))


recorder = ProcessAutoRecorder(
    db=db,
    on_status_change=_on_recorder_status,
    on_raw_event=_on_raw_event,
)
_initial_settings = load_settings()
stats_watcher = KovaaksFolderWatcher(
    db=db,
    stats_dir=str(_initial_settings.get("kovaaks_stats_dir") or ""),
    poll_interval_sec=float(_initial_settings.get("scan_interval_sec") or 5.0),
)
if _initial_settings.get("auto_scan_enabled") and stats_watcher.stats_dir:
    stats_watcher.start()
if _initial_settings.get("auto_watch_enabled"):
    recorder.start_watching()

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ------------------------------------------------------------------
# リクエストモデル
# ------------------------------------------------------------------
class ConditionTagsRequest(BaseModel):
    eye_fatigue: int = 3
    hand_feel: str = "normal"
    warmup: bool = False
    focus_tag: str = "normal"
    sleep_hours: Optional[float] = None
    note: str = ""


class LoggerActionRequest(BaseModel):
    action: str  # "start_watch" | "stop_watch" | "start_manual" | "stop_manual"
    app_name: str = "kovaaks"


class VideoInspectRequest(BaseModel):
    video_path: str


class ScannerConfigRequest(BaseModel):
    stats_dir: str = ""
    auto_detect: bool = False


class ScannerWatchRequest(BaseModel):
    enabled: bool


class AppSettingsRequest(BaseModel):
    fire_triggers: Optional[list[str]] = None
    default_cm_per_360: Optional[float] = None
    default_dpi: Optional[int] = None
    smoothing_method: Optional[str] = None
    evxl_profile_url: Optional[str] = None
    pad_width_cm: Optional[float] = None
    pad_height_cm: Optional[float] = None
    vrf_dir: Optional[str] = None
    vrf_parser_command: Optional[str] = None
    vrf_subject: Optional[str] = None


class MilestoneRequest(BaseModel):
    date_str: str  # "YYYY-MM-DD"
    category: str = "device"  # "device" | "pad" | "skate" | "sens" | "other"
    label: str
    note: str = ""


class ValorantAnalyzeRawRequest(BaseModel):
    raw_filename: str
    save_to_db: bool = False
    scenario_label: str = "VALORANT Match"


class ValorantExtractClipRequest(BaseModel):
    video_path: str
    burst_ts_ms: int
    video_start_ms: Optional[int] = None
    margin_sec: float = 3.0


class HandCamStartRequest(BaseModel):
    device_index: int = 0


class HandCamCalibrateRequest(BaseModel):
    norm_x: float
    norm_y: float
    home_radius: Optional[float] = None


class HandCamRadiusRequest(BaseModel):
    home_radius: float


class HandCamRectRequest(BaseModel):
    rect: list[float]  # [x1, y1, x2, y2] (0..1 正規化座標)


class HandCamOrientationRequest(BaseModel):
    mode: str = "auto"  # "auto" | "0" | "90" | "180" | "270"


class HandCamIngestRequest(BaseModel):
    samples: list[dict[str, Any]]
    session_id: Optional[str] = None
    orientation_deg: Optional[int] = None


class HandCamRefImageRequest(BaseModel):
    data_url: str  # "data:image/jpeg;base64,..."
    home_x: float = 0.5
    home_y: float = 0.55
    home_radius: float = 0.14
    orientation_deg: Optional[int] = None


# ------------------------------------------------------------------
# 画面配信
# ------------------------------------------------------------------
@app.get("/")
def index() -> HTMLResponse:
    """index.html へ起動時セッション・トークンと静的アセットのキャッシュバスターを埋め込んで配信する。"""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    meta_tag = f'<meta name="aim-token" content="{APP_SESSION_TOKEN}" />'
    if "</head>" in html:
        html = html.replace("</head>", f"  {meta_tag}\n</head>", 1)
    else:
        html = meta_tag + html
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={APP_ASSET_VERSION}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={APP_ASSET_VERSION}"')
    html = html.replace('src="/static/handcam_mp.js"', f'src="/static/handcam_mp.js?v={APP_ASSET_VERSION}"')
    return HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response

    return Response(status_code=204)


# ------------------------------------------------------------------
# 分析・可視化 API
# ------------------------------------------------------------------
@app.get("/api/dashboard")
def get_dashboard(
    scenario: Optional[str] = None,
    source: Optional[str] = None,
    session_id: Optional[str] = None,
    run_id: Optional[str] = None,
    date_filter: Optional[str] = None,
    dir_bins: int = 8,
    cohens_mode: str = "all",
    unit_mode: str = "deg",
    profile_granularity: str = "weekly",
) -> dict[str, Any]:
    """ダッシュボード描画に必要な全分析結果を一括返却する。"""
    from datetime import datetime

    sc_filter = scenario if scenario and scenario != "ALL" else None
    src_filter = source if source and source != "ALL" else None
    sess_filter = session_id if session_id and session_id != "ALL" else None
    dt_filter = date_filter.strip() if date_filter and date_filter != "ALL" else None
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    if dt_filter:
        try:
            d0 = datetime.strptime(dt_filter, "%Y-%m-%d")
            start_ms = int(d0.timestamp() * 1000)
            end_ms = start_ms + 24 * 3600 * 1000 - 1
        except ValueError:
            dt_filter = None

    event_limit = 5000
    total_event_count = db.count_events(
        scenario=sc_filter,
        source=src_filter,
        session_id=sess_filter,
        start_ms=start_ms,
        end_ms=end_ms,
    )
    events = db.query_events(
        scenario=sc_filter,
        source=src_filter,
        session_id=sess_filter,
        start_ms=start_ms,
        end_ms=end_ms,
        limit=event_limit,
    )
    base_loaded_count = len(events)
    run_truncated = False
    # run_id 指定時は、5000件境界での部分取得を防ぐため条件付きで対象ランを全件置換取得
    if run_id:
        run_limit = 50_000
        run_evs = db.query_events(
            scenario=sc_filter,
            source=src_filter,
            session_id=sess_filter,
            run_id=run_id,
            start_ms=start_ms,
            end_ms=end_ms,
            limit=run_limit,
        )
        run_truncated = len(run_evs) >= run_limit
        if run_evs:
            events = [e for e in events if e.get("run_id") != run_id]
            events = sorted(events + run_evs, key=lambda e: int(e["timestamp_ms"]))

    runs = db.list_runs(
        scenario=sc_filter,
        source=src_filter,
        start_ms=start_ms,
        end_ms=end_ms,
        limit=2000,
    )
    # ヒートマップ自体は日付フィルタ前の全ランから生成（別の日付へすぐ切り替えられるように）
    all_runs_for_heatmap = db.list_runs(limit=2000) if (sc_filter or dt_filter) else runs
    daily_heatmap = compute_daily_heatmap(all_runs_for_heatmap)
    sessions = db.list_sessions(limit=50)
    scenarios = db.list_scenarios()
    for sc in scenarios:
        cat = classify_aim_category(sc["scenario"])
        sc["aim_category"] = cat
        sc["aim_category_label"] = CATEGORY_LABELS[cat]

    summary = compute_summary_metrics(events, unit_mode=unit_mode)
    summary["run_count"] = len(runs)
    # Raw Input 未紐付けの過去CSVランのみがある場合も KPI を runs から補完
    if summary.get("avg_score") is None and runs:
        summary["avg_score"] = round(sum(float(r["score"]) for r in runs) / len(runs), 2)
    # Raw Input 未紐付けの過去CSVラン、またはイベント命中が0%のときは runs の正確な命中率で補完
    if (summary.get("hit_rate") is None or summary.get("hit_rate") == 0.0) and runs:
        accs = [float(r["accuracy"]) * 100.0 for r in runs if r.get("accuracy") is not None]
        if accs:
            summary["hit_rate"] = round(sum(accs) / len(accs), 1)
    if summary.get("avg_ttk_ms") is None and runs:
        ttks = [float(r["avg_ttk_ms"]) for r in runs if r.get("avg_ttk_ms") is not None]
        if ttks:
            summary["avg_ttk_ms"] = round(sum(ttks) / len(ttks), 1)

    # 一覧表示用に直近60イベント（run_id 指定時は該当ランを優先絞り込み）
    filtered_for_list = [e for e in events if e.get("run_id") == run_id] if run_id else events
    recent_events = [
        {
            "event_id": e["event_id"],
            "run_id": e.get("run_id"),
            "scenario": e["scenario"],
            "source": e["source"],
            "elapsed_min": e["elapsed_min"],
            "direction_sector": e["direction_sector"],
            "path_efficiency": e["path_efficiency"],
            "overshoot_ratio": round(float(e.get("overshoot_ratio") or 0.0) * 100.0, 1),
            "micro_correction_ms": e["micro_correction_ms"],
            "jerk_rms": e.get("jerk_rms_deg") if (unit_mode == "deg" and e.get("jerk_rms_deg") is not None) else e["jerk_rms"],
            "on_shot_drift_px": e["on_shot_drift_px"],
            "on_shot_drift_dynamic": e.get("on_shot_drift_dynamic"),
            "confirm_time_ms": e["confirm_time_ms"],
            "hit": e["hit"],
            "run_score": e["run_score"],
            "run_score_percentile": e["run_score_percentile"],
        }
        for e in filtered_for_list[-60:][::-1]
    ]

    scenario_run_counts = {s["scenario"]: int(s.get("run_count") or 0) for s in scenarios}
    recent_runs = []
    for r in runs[:30]:
        pct = r.get("score_percentile")
        sc_n = scenario_run_counts.get(r["scenario"], 0)
        top_pct = (
            max(1, round((1.0 - float(pct)) * 100.0))
            if (pct is not None and sc_n >= 2)
            else None
        )
        recent_runs.append(
            {
                "run_id": r["run_id"],
                "scenario": r["scenario"],
                "started_at_ms": r["started_at_ms"],
                "score": r["score"],
                "accuracy": round(float(r["accuracy"]) * 100.0, 1) if r.get("accuracy") is not None else None,
                "avg_ttk_ms": r["avg_ttk_ms"],
                "kills": r["kills"],
                "score_percentile": round(float(pct) * 100.0, 0) if pct is not None else None,
                "top_percent": top_pct,
                "is_best": bool(pct is not None and float(pct) >= 0.9999 and sc_n >= 2),
                "scenario_run_count": sc_n,
            }
        )

    latest_comp = compute_latest_run_comparison(
        runs, events, unit_mode=unit_mode, target_run_id=run_id
    )
    daily_diag = compute_daily_diagnosis(runs, events)
    settings_comp = compute_settings_comparison(runs, events)

    # 統合推移グラフ用の3シリーズ（same_scenario / recent_30 / today_session）
    evs_count_by_run: dict[str, int] = {}
    for e in events:
        rid = e.get("run_id")
        if rid:
            evs_count_by_run[rid] = evs_count_by_run.get(rid, 0) + 1

    def _fmt_run_point(r: dict[str, Any], active_id: Optional[str]) -> dict[str, Any]:
        return {
            "run_id": r["run_id"],
            "scenario": r["scenario"],
            "started_at_ms": r["started_at_ms"],
            "score": round(float(r["score"]), 2),
            "accuracy": round(float(r["accuracy"]) * 100.0, 1) if r.get("accuracy") is not None else None,
            "avg_ttk_ms": round(float(r["avg_ttk_ms"]), 1) if r.get("avg_ttk_ms") is not None else None,
            "event_count": evs_count_by_run.get(r["run_id"], 0),
            "is_active": r["run_id"] == active_id,
        }

    active_rid = latest_comp.get("run_id") if latest_comp.get("ready") else None
    sorted_runs_desc = sorted(runs, key=lambda r: int(r.get("started_at_ms") or 0), reverse=True)
    latest_ts_ms = int(sorted_runs_desc[0]["started_at_ms"]) if sorted_runs_desc else 0
    today_runs_desc = [
        r for r in sorted_runs_desc if latest_ts_ms - int(r.get("started_at_ms") or 0) <= 2 * 3600 * 1000
    ]
    same_sc_name = latest_comp.get("scenario") if latest_comp.get("ready") else None
    same_sc_desc = [r for r in sorted_runs_desc if r["scenario"] == same_sc_name] if same_sc_name else []

    trend_series = {
        "same_scenario": [_fmt_run_point(r, active_rid) for r in reversed(same_sc_desc[:30])],
        "recent_30": [_fmt_run_point(r, active_rid) for r in reversed(sorted_runs_desc[:30])],
        "today_session": [_fmt_run_point(r, active_rid) for r in reversed(today_runs_desc[:30])],
    }

    # 今日セッションの疲労ミニ指標（数値のみ・解釈文なし）
    today_run_ids = {r["run_id"] for r in today_runs_desc}
    today_evs = [e for e in events if e.get("run_id") in today_run_ids]
    session_span_min = (
        round((int(today_runs_desc[0]["started_at_ms"]) - int(today_runs_desc[-1]["started_at_ms"])) / 60000.0, 1)
        if len(today_runs_desc) >= 2
        else 0.0
    )
    jerk_key = "jerk_rms_deg" if unit_mode == "deg" else "jerk_rms"
    today_jerks = [float(e[jerk_key]) for e in today_evs if e.get(jerk_key) is not None]
    jerk_delta_pct = None
    if len(today_jerks) >= 6:
        mid = len(today_jerks) // 2
        j1 = sum(today_jerks[:mid]) / mid
        j2 = sum(today_jerks[mid:]) / (len(today_jerks) - mid)
        if j1 > 1e-6:
            jerk_delta_pct = round((j2 - j1) / j1 * 100.0, 1)

    session_fatigue_mini = {
        "today_run_count": len(today_runs_desc),
        "session_span_min": session_span_min,
        "avg_rel_score_pct": daily_diag.get("avg_rel_pct") if daily_diag.get("ready") else None,
        "jerk_half_delta_pct": jerk_delta_pct,
    }

    # Phase 3 拡張集計（ラン内3分割・30分自動セッション・カテゴリ横断推移・マイルストーン・VALORANT比較）
    all_runs_global = db.list_runs(limit=2000) if sc_filter else runs
    all_events_global = db.query_events(limit=5000) if (sc_filter or src_filter) else events
    in_run_segments = compute_in_run_segments(
        runs, events, target_run_id=run_id, unit_mode=unit_mode
    )
    auto_sessions = compute_auto_session_curve(all_runs_global)
    category_profile = compute_category_skill_profile(
        all_runs_global, all_events_global, granularity=profile_granularity, unit_mode=unit_mode
    )
    valorant_gap = compute_trainer_vs_valorant_gap(all_events_global, unit_mode=unit_mode)
    milestones = db.list_milestones()
    raw_log_files = (
        [
            p.name
            for p in sorted(
                list(RAW_LOG_DIR.glob("*.jsonl")) + list(RAW_LOG_DIR.glob("*.jsonl.gz")),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )[:30]
        ]
        if RAW_LOG_DIR.exists()
        else []
    )

    return {
        "summary": summary,
        "truncation": {
            "limit": event_limit,
            "loaded": base_loaded_count,
            "total": total_event_count,
            "is_truncated": total_event_count > base_loaded_count,
            "run_truncated": run_truncated,
            "scope": "最新5,000イベント基準（要約・方向バイアス・Cohen's d・疲労・HandCam集計に適用）",
        },
        "latest_comparison": latest_comp,
        "trend_series": trend_series,
        "session_fatigue_mini": session_fatigue_mini,
        "settings_comparison": settings_comp,
        "bias_8dir": compute_8dir_bias(events, num_bins=dir_bins),
        "good_vs_bad": compute_good_vs_bad_factors(events, mode=cohens_mode, unit_mode=unit_mode),
        "fatigue": compute_fatigue_leading_indicators(events),
        "in_run_segments": in_run_segments,
        "auto_sessions": auto_sessions,
        "category_profile": category_profile,
        "daily_heatmap": daily_heatmap,
        "progress": compute_progress(all_runs_global),
        "benchmarks": {
            **compute_benchmarks(
                all_runs_global, *load_benchmark_tables(DATA_DIR / "benchmarks")
            ),
            "evxl_profile_url": (lambda u: u if re.fullmatch(r"https://evxl\.app/u/[0-9]{1,20}/?", u or "") else "")(load_settings().get("evxl_profile_url")),
        },
        "handcam_analytics": compute_handcam_analytics(
            events,
            unit_mode=unit_mode,
            pad_roi=handcam.get_status().get("pad_roi"),
            orientation_deg=int(handcam.get_status().get("orientation_deg") or 0),
        ),
        "pad_usage": compute_pad_usage(
            events,
            pad_roi=handcam.get_status().get("pad_roi"),
            orientation_deg=int(handcam.get_status().get("orientation_deg") or 0),
            pad_width_cm=load_settings().get("pad_width_cm") or None,
            pad_height_cm=load_settings().get("pad_height_cm") or None,
            cm_per_360=load_settings().get("default_cm_per_360"),
        ),
        "sensitivity_candidates": compute_sensitivity_candidates(
            all_runs_global,
            all_events_global,
            default_dpi=load_settings().get("default_dpi"),
        ),
        "vrf": compute_vrf(load_settings(), DATA_DIR),
        "handcam_status": handcam.get_status(),
        "valorant_gap": valorant_gap,
        "milestones": milestones,
        "raw_log_files": raw_log_files,
        "app_settings": _masked_settings(),
        "scenarios": scenarios,
        "sessions": sessions,
        "recent_events": recent_events,
        "recent_runs": recent_runs,
        "selected_run_id": active_rid,
        "selected_date": dt_filter,
        "logger_status": recorder.get_status(),
        "scanner_status": stats_watcher.get_status(),
    }


@app.get("/api/export/prompt")
def export_ai_prompt(
    scenario: Optional[str] = None,
    source: Optional[str] = None,
    session_id: Optional[str] = None,
    dir_bins: int = 16,
    template: str = "full",
) -> dict[str, Any]:
    """現在の分析結果をAI相談用プロンプト（マークダウン）として生成して返す。"""
    dash = get_dashboard(
        scenario=scenario, source=source, session_id=session_id, dir_bins=dir_bins
    )
    prompt_text = build_ai_coaching_prompt(
        dash, template=template, scenario_filter=scenario or "ALL"
    )
    return {
        "template": template,
        "scenario": scenario or "ALL",
        "prompt": prompt_text,
        "char_count": len(prompt_text),
    }


@app.get("/api/export/bundle")
def export_ai_bundle(
    scenario: Optional[str] = None,
    source: Optional[str] = None,
    session_id: Optional[str] = None,
    dir_bins: int = 16,
    include_raw: bool = True,
) -> Response:
    """
    AI（ChatGPT / Gemini / Claude等）へそのまま添付できるオールインワン分析JSONを生成してダウンロードする。
    最新ランに紐づく Raw Input 生ログ（t, dx, dy, click, key）も同梱する。
    """
    sc_filter = scenario if scenario and scenario != "ALL" else None
    src_filter = source if source and source != "ALL" else None
    sess_filter = session_id if session_id and session_id != "ALL" else None

    dash = get_dashboard(
        scenario=scenario, source=source, session_id=session_id, dir_bins=dir_bins
    )
    runs = db.list_runs(scenario=sc_filter, source=src_filter, limit=500)
    events = db.query_events(
        scenario=sc_filter, source=src_filter, session_id=sess_filter, limit=2000
    )

    # 最新ランに対応する Raw Input 生ログを抽出（サイズ過大防止のため最大 15,000 サンプル）
    latest_raw_samples: list[dict[str, Any]] = []
    latest_raw_meta: dict[str, Any] = {}
    if include_raw and runs:
        target_run = runs[0]
        sess = db.get_session(target_run["session_id"])
        raw_path_str = sess.get("raw_log_path") if sess else None
        if raw_path_str and Path(raw_path_str).exists():
            all_raw = load_raw_jsonl(raw_path_str)
            start_ms = int(target_run["started_at_ms"]) - 2000
            end_ms = int(target_run["started_at_ms"] + float(target_run["duration_sec"]) * 1000) + 2000
            matched = [s for s in all_raw if start_ms <= int(s.get("t", 0)) <= end_ms]
            latest_raw_samples = matched[:15000]
            latest_raw_meta = {
                "run_id": target_run["run_id"],
                "scenario": target_run["scenario"],
                "score": target_run["score"],
                "started_at_ms": target_run["started_at_ms"],
                "duration_sec": target_run["duration_sec"],
                "sample_count": len(latest_raw_samples),
                "total_matched_samples": len(matched),
            }

    # AIが全文を高速に読み込めるよう、軌跡配列は最新60イベントのみ保持し、残りは9指標のみにする
    trimmed_events: list[dict[str, Any]] = []
    recent_slice = events[-500:]
    keep_traj_from = max(0, len(recent_slice) - 60)
    for idx, ev in enumerate(recent_slice):
        if idx < keep_traj_from:
            ev_copy = {k: v for k, v in ev.items() if k != "trajectory"}
            trimmed_events.append(ev_copy)
        else:
            trimmed_events.append(ev)

    bundle = {
        "ai_instruction": (
            "このファイルは FPS（KovaaK's / VALORANT）の自己分析ツール（AIM Insight Lab）が出力した"
            "実測データ（リザルト + Windows Raw Input 操作ログ + 9指標 + 軌跡 + 統計比較）です。"
            "画面映像は含まれないため、数値・生操作ログから確実に言える操作特性と、"
            "プレイヤー本人が実プレイで確認すべき仮説を分けて具体的に分析・アドバイスしてください。"
        ),
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "filter": {"scenario": scenario or "ALL", "source": source or "ALL", "dir_bins": dir_bins},
        "summary": dash["summary"],
        "latest_comparison": dash["latest_comparison"],
        "good_vs_bad_cohens_d": dash["good_vs_bad"],
        "direction_bias": dash["bias_8dir"],
        "fatigue": dash["fatigue"],
        "settings_comparison": dash["settings_comparison"],
        "runs": runs[:200],
        "events": trimmed_events,
        "latest_run_raw_input": {
            "meta": latest_raw_meta,
            "samples": latest_raw_samples,
        },
    }

    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", (sc_filter or "all_scenarios")).strip("_")[:40]
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"aim_analysis_{safe_name}_{ts}.json"
    content = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return Response(
        content=content,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/export/events-csv")
def export_events_csv(
    scenario: Optional[str] = None,
    source: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Response:
    """選択条件のイベント9指標をフラットなCSV（UTF-8 BOM付）でダウンロードする。"""
    sc_filter = scenario if scenario and scenario != "ALL" else None
    src_filter = source if source and source != "ALL" else None
    sess_filter = session_id if session_id and session_id != "ALL" else None

    events = db.query_events(
        scenario=sc_filter, source=src_filter, session_id=sess_filter, limit=5000
    )
    cols = [
        "event_id", "run_id", "session_id", "source", "scenario", "timestamp_ms", "elapsed_min",
        "direction_deg", "direction_sector", "path_efficiency", "peak_velocity",
        "overshoot_px", "undershoot_px", "overshoot_ratio", "undershoot_ratio",
        "micro_correction_ms", "reversal_count", "jerk_rms",
        "on_shot_drift_px", "on_shot_drift_deg", "confirm_time_ms",
        "reversal_latency_ms", "tracking_velocity_sd",
        "total_distance_px", "total_duration_ms",
        "hit", "ttk_ms", "run_score", "run_score_percentile",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for ev in events:
        writer.writerow(ev)

    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", (sc_filter or "all_scenarios")).strip("_")[:40]
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"aim_events_{safe_name}_{ts}.csv"
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/live-state")
def get_live_state() -> dict[str, Any]:
    """フロントエンド自動更新用の超軽量ポーリングAPI（新規CSV/イベント検知＆ロガー状態）。"""
    with db.connect() as conn:
        run_row = conn.execute(
            "SELECT COUNT(*) AS cnt, MAX(started_at_ms) AS latest_ts FROM runs"
        ).fetchone()
        ev_row = conn.execute(
            "SELECT COUNT(*) AS cnt, MAX(timestamp_ms) AS latest_ts FROM events"
        ).fetchone()
    return {
        "run_count": int(run_row["cnt"] or 0),
        "latest_run_ts": int(run_row["latest_ts"] or 0),
        "event_count": int(ev_row["cnt"] or 0),
        "latest_event_ts": int(ev_row["latest_ts"] or 0),
        "logger_status": recorder.get_status(),
        "scanner_status": stats_watcher.get_status(),
    }


@app.get("/api/trajectories/ghosts")
def get_ghost_trajectories(
    scenario: Optional[str] = None,
    limit: int = 5,
) -> dict[str, Any]:
    """
    同一シナリオの好調イベント（上位20%優先）から最大 limit 本の軌跡を取得し、
    始点(0,0) -> 終点(1,0) に回転・スケール正規化したゴースト点列を返す。
    """
    import math

    sc_filter = scenario if scenario and scenario != "ALL" else None
    events = db.query_events(scenario=sc_filter, limit=1000)
    with_traj = [e for e in events if e.get("trajectory") and len(e["trajectory"]) >= 5]
    if not with_traj:
        return {"ghosts": []}

    good = [
        e for e in with_traj
        if e.get("run_score_percentile") is not None and float(e["run_score_percentile"]) >= 0.80
    ]
    pool = good if len(good) >= 2 else sorted(
        with_traj, key=lambda e: float(e.get("run_score") or 0.0), reverse=True
    )

    ghosts: list[dict[str, Any]] = []
    for ev in pool[: max(1, min(limit, 8))]:
        pts = ev["trajectory"]
        x0, y0 = float(pts[0]["x"]), float(pts[0]["y"])
        x1, y1 = float(pts[-1]["x"]), float(pts[-1]["y"])
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            continue
        angle = math.atan2(dy, dx)
        ca, sa = math.cos(-angle), math.sin(-angle)
        norm_pts = []
        for p in pts:
            rx = (float(p["x"]) - x0) / dist
            ry = (float(p["y"]) - y0) / dist
            nx = rx * ca - ry * sa
            ny = rx * sa + ry * ca
            norm_pts.append({"x": round(nx, 4), "y": round(ny, 4)})
        ghosts.append(
            {
                "event_id": ev["event_id"],
                "run_score": ev.get("run_score"),
                "path_efficiency": ev.get("path_efficiency"),
                "points": norm_pts,
            }
        )
    return {"ghosts": ghosts}


@app.get("/api/events/{event_id}")
def get_event_detail(event_id: str) -> dict[str, Any]:
    """単一イベントの詳細指標と軌跡データ（Canvas描画用）を返す。"""
    ev = db.get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="イベントが見つかりません")
    return ev


# ------------------------------------------------------------------
# セッション＆10秒コンディションタグ API（Phase 2）
# ------------------------------------------------------------------
@app.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    return db.list_sessions(limit=100)


@app.post("/api/sessions/{session_id}/tags")
def save_session_tags(session_id: str, payload: ConditionTagsRequest) -> dict[str, Any]:
    """セッションの10秒コンディションタグを更新し、紐づく全イベントに反映する。"""
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="セッションが見つかりません")
    tags = ConditionTags(
        eye_fatigue=max(1, min(5, payload.eye_fatigue)),
        hand_feel=payload.hand_feel,
        warmup=payload.warmup,
        focus_tag=payload.focus_tag,
        sleep_hours=payload.sleep_hours,
        note=payload.note,
    )
    db.update_session_tags(session_id, tags)
    return {"status": "ok", "session_id": session_id, "tags": tags.to_dict()}


# ------------------------------------------------------------------
# データ取り込み API（KovaaK's CSV + Raw Input JSONL）
# ------------------------------------------------------------------
@app.post("/api/import/kovaaks")
async def import_kovaaks(
    csv_file: UploadFile = File(...),
    raw_log_file: Optional[UploadFile] = File(None),
    session_id: Optional[str] = Form(None),
) -> dict[str, Any]:
    """KovaaK's Stats CSV と（任意の）Raw Input JSONL をアップロードして解析・DB登録する。"""
    ensure_data_dirs()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        tmp_csv = _ensure_within_dir(
            tmp_root / _safe_filename(csv_file.filename, "kovaaks_stats.csv"),
            tmp_root,
        )
        _save_upload_with_limit(csv_file, tmp_csv, MAX_CSV_UPLOAD_BYTES)

        parsed_run = parse_kovaaks_csv(tmp_csv)

        # セッション解決
        sid = _safe_id(session_id, f"sess_import_{time.strftime('%Y%m%d_%H%M%S')}") if session_id else f"sess_import_{time.strftime('%Y%m%d_%H%M%S')}"
        existing_sess = db.get_session(sid)
        if existing_sess:
            sess_start = int(existing_sess["started_at_ms"])
            cond_tags = ConditionTags.from_dict(existing_sess["tags"])
        else:
            sess_start = parsed_run.started_at_ms
            cond_tags = ConditionTags()
            db.upsert_session(
                SessionRecord(
                    session_id=sid,
                    source="aim_trainer",
                    app_name="kovaaks",
                    started_at_ms=sess_start,
                    ended_at_ms=int(parsed_run.started_at_ms + parsed_run.duration_sec * 1000),
                    tags=cond_tags,
                )
            )

        run_rec = parsed_run.to_run_record(sid)
        db.upsert_run(run_rec)

        inserted_events = 0
        raw_samples: list[dict[str, Any]] = []
        if raw_log_file is not None:
            safe_raw_name = _safe_filename(raw_log_file.filename, "raw.jsonl")
            saved_raw = _ensure_within_dir(RAW_LOG_DIR / f"{sid}_{safe_raw_name}", RAW_LOG_DIR)
            _save_upload_with_limit(raw_log_file, saved_raw, MAX_RAW_UPLOAD_BYTES)
            all_samples = load_raw_jsonl(saved_raw)
            matched = match_raw_log_to_run(all_samples, parsed_run)
            raw_samples = matched if matched else all_samples

        if raw_samples:
            events = build_unified_events(
                raw_samples=raw_samples,
                session_id=sid,
                session_start_ms=sess_start,
                scenario=parsed_run.scenario,
                source="aim_trainer",
                tags=cond_tags,
                kovaaks_run=parsed_run,
            )
            inserted_events = db.insert_events(events, run_id=parsed_run.run_id)

        db.recompute_percentiles(parsed_run.scenario)

    return {
        "status": "ok",
        "session_id": sid,
        "run_id": parsed_run.run_id,
        "scenario": parsed_run.scenario,
        "score": parsed_run.score,
        "inserted_events": inserted_events,
    }


# ------------------------------------------------------------------
# 手元カメラ（HandCam）リアルタイム監視・キャリブレーション API
# ------------------------------------------------------------------
@app.get("/api/handcam/cameras")
def api_handcam_cameras() -> dict[str, Any]:
    return {"cameras": list_available_cameras()}


@app.get("/api/handcam/status")
def api_handcam_status() -> dict[str, Any]:
    return handcam.get_status()


@app.post("/api/handcam/start")
def api_handcam_start(payload: HandCamStartRequest) -> dict[str, Any]:
    handcam.start(device_index=payload.device_index)
    # すでにRaw Input記録中ならそのまま連動記録を開始
    if recorder.is_recording and recorder.active_session_id:
        handcam.start_recording(recorder.active_session_id)
    return handcam.get_status()


@app.post("/api/handcam/stop")
def api_handcam_stop() -> dict[str, Any]:
    handcam.stop()
    return handcam.get_status()


@app.post("/api/handcam/calibrate")
def api_handcam_calibrate(payload: HandCamCalibrateRequest) -> dict[str, Any]:
    return handcam.calibrate_home(
        norm_x=payload.norm_x,
        norm_y=payload.norm_y,
        home_radius=payload.home_radius,
    )


@app.post("/api/handcam/radius")
def api_handcam_radius(payload: HandCamRadiusRequest) -> dict[str, Any]:
    return handcam.update_radius(payload.home_radius)


@app.post("/api/handcam/pad-roi")
def api_handcam_pad_roi(payload: HandCamRectRequest) -> dict[str, Any]:
    return handcam.set_pad_roi(payload.rect)


@app.post("/api/handcam/exclude-mask")
def api_handcam_exclude_mask(payload: HandCamRectRequest) -> dict[str, Any]:
    return handcam.add_exclude_mask(payload.rect)


@app.post("/api/handcam/clear-masks")
def api_handcam_clear_masks() -> dict[str, Any]:
    return handcam.clear_masks()


@app.post("/api/handcam/orientation")
def api_handcam_orientation(payload: HandCamOrientationRequest) -> dict[str, Any]:
    return handcam.set_orientation(payload.mode)


@app.post("/api/handcam/ingest")
def api_handcam_ingest(payload: HandCamIngestRequest) -> dict[str, Any]:
    """ブラウザ側 MediaPipe (30fps) から送られた手元・手首サンプルを JSONL へ追記保存する。"""
    if payload.orientation_deg is not None and handcam._orientation_auto:
        new_deg = int(payload.orientation_deg) % 360
        if new_deg in (0, 90, 180, 270) and handcam._orientation_deg != new_deg:
            handcam._orientation_deg = new_deg
            handcam._save_config()
    if len(payload.samples) > MAX_HANDCAM_SAMPLES_PER_REQ:
        raise HTTPException(
            status_code=413,
            detail=f"1リクエストのサンプル上限（{MAX_HANDCAM_SAMPLES_PER_REQ}件）を超えています",
        )
    if not payload.samples:
        return {"status": "ok", "saved": 0}
    HANDCAM_LOG_DIR.mkdir(parents=True, exist_ok=True)
    raw_sid = payload.session_id or recorder.active_session_id or f"sess_handcam_{time.strftime('%Y%m%d')}"
    sid = _safe_id(raw_sid, f"sess_handcam_{time.strftime('%Y%m%d')}")
    out_path = _ensure_within_dir(HANDCAM_LOG_DIR / f"{sid}.jsonl", HANDCAM_LOG_DIR)
    lines = [json.dumps(s, separators=(",", ":")) for s in payload.samples]
    with out_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return {"status": "ok", "session_id": sid, "saved": len(lines)}


@app.post("/api/handcam/save-ref")
def api_handcam_save_ref(payload: HandCamRefImageRequest) -> dict[str, Any]:
    """ブラウザ側 MediaPipe キャリブレーション時の背景静止画とホーム座標を保存する。"""
    import base64

    if len(payload.data_url.encode("utf-8")) > MAX_HANDCAM_REF_URL_BYTES:
        raise HTTPException(status_code=413, detail="参照画像サイズが上限（2MB）を超えています")

    if "," in payload.data_url:
        b64_part = payload.data_url.split(",", 1)[1]
    else:
        b64_part = payload.data_url
    try:
        img_bytes = base64.b64decode(b64_part)
        HANDCAM_REF_IMAGE.parent.mkdir(parents=True, exist_ok=True)
        HANDCAM_REF_IMAGE.write_bytes(img_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"画像保存失敗: {exc}") from exc

    handcam._home_x = float(payload.home_x)
    handcam._home_y = float(payload.home_y)
    handcam._home_radius = float(payload.home_radius)
    handcam._calibrated = True
    if payload.orientation_deg is not None and handcam._orientation_auto:
        new_deg = int(payload.orientation_deg) % 360
        if new_deg in (0, 90, 180, 270):
            handcam._orientation_deg = new_deg
    handcam._save_config()
    return {"status": "ok", "has_ref_image": True}


@app.get("/api/handcam/snapshot")
def api_handcam_snapshot() -> Response:
    jpg = handcam.get_preview_jpeg()
    if jpg is None:
        return Response(status_code=204)
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/handcam/ref-image")
def api_handcam_ref_image() -> Response:
    if not HANDCAM_REF_IMAGE.exists():
        return Response(status_code=204)
    return FileResponse(str(HANDCAM_REF_IMAGE), media_type="image/jpeg")


# ------------------------------------------------------------------
# Phase 3: マイルストーン管理 ＆ VALORANT 実戦統合 API
# ------------------------------------------------------------------
@app.get("/api/milestones")
def api_list_milestones() -> list[dict[str, Any]]:
    return db.list_milestones()


@app.post("/api/milestones")
def api_create_milestone(payload: MilestoneRequest) -> dict[str, Any]:
    from datetime import datetime

    try:
        dt = datetime.strptime(payload.date_str.strip(), "%Y-%m-%d")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="日付は YYYY-MM-DD 形式で指定してください。") from exc
    mid = f"ms_{int(dt.timestamp())}_{int(time.time() * 1000) % 10000}"
    db.upsert_milestone(
        milestone_id=mid,
        date_ms=int(dt.timestamp() * 1000),
        category=payload.category,
        label=payload.label.strip(),
        note=payload.note.strip(),
    )
    return {"status": "ok", "milestone_id": mid, "milestones": db.list_milestones()}


@app.delete("/api/milestones/{milestone_id}")
def api_delete_milestone(milestone_id: str) -> dict[str, Any]:
    deleted = db.delete_milestone(milestone_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="マイルストーンが見つかりません")
    return {"status": "ok", "milestones": db.list_milestones()}


@app.post("/api/valorant/analyze-raw")
def api_valorant_analyze_raw(payload: ValorantAnalyzeRawRequest) -> dict[str, Any]:
    """Raw Input ログから VALORANT の WASD×射撃 / CTRL 同期ズレ解析を行い、任意でDBへ実戦イベント登録する。"""
    target_path = (RAW_LOG_DIR / Path(payload.raw_filename).name).resolve()
    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Rawログが見つかりません: {payload.raw_filename}")

    samples = load_raw_jsonl(target_path)
    settings = load_settings()
    triggers = list(settings.get("fire_triggers") or ["LMB"])
    sync_result = analyze_valorant_key_sync(samples, fire_triggers=triggers)

    inserted_events = 0
    if payload.save_to_db and samples:
        sid = target_path.stem
        t0 = int(samples[0].get("t", int(time.time() * 1000)))
        t1 = int(samples[-1].get("t", t0))
        db.upsert_session(
            SessionRecord(
                session_id=sid,
                source="valorant_match",
                app_name="valorant",
                started_at_ms=t0,
                ended_at_ms=t1,
                raw_log_path=str(target_path),
            )
        )
        events = build_unified_events(
            raw_samples=samples,
            session_id=sid,
            session_start_ms=t0,
            scenario=payload.scenario_label or "VALORANT Match",
            source="valorant_match",
        )
        inserted_events = db.insert_events(events, run_id=f"val_{sid}")

    return {
        "status": "ok",
        "raw_filename": target_path.name,
        "inserted_events": inserted_events,
        "sync": sync_result,
    }


@app.post("/api/valorant/extract-clip")
def api_valorant_extract_clip(payload: ValorantExtractClipRequest) -> dict[str, Any]:
    """イベント駆動で録画から指定バースト前後3秒クリップのみをオンデマンド抽出する。"""
    try:
        res = extract_burst_clip(
            video_path=payload.video_path,
            burst_ts_ms=payload.burst_ts_ms,
            video_start_ms=payload.video_start_ms,
            margin_sec=payload.margin_sec,
        )
        return {"status": "ok", **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Phase 3 拡張プレビュー API：VALORANT 録画メタ情報確認
# ------------------------------------------------------------------
@app.post("/api/phase3/inspect-valorant-video")
def api_inspect_valorant_video(payload: VideoInspectRequest) -> dict[str, Any]:
    """ローカルの VALORANT 録画ファイルのメタ情報を読み取る（Phase 3 基盤）。"""
    try:
        meta = inspect_valorant_video(payload.video_path)
        return {
            "status": "ok",
            "video": {
                "path": meta.path,
                "fps": meta.fps,
                "width": meta.width,
                "height": meta.height,
                "duration_sec": meta.duration_sec,
                "frame_count": meta.frame_count,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------
# ロガー制御 API
# ------------------------------------------------------------------
@app.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return _masked_settings()


@app.post("/api/settings")
def api_update_settings(payload: AppSettingsRequest) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if payload.fire_triggers is not None and len(payload.fire_triggers) > 0:
        updates["fire_triggers"] = [t.strip().upper() for t in payload.fire_triggers if t.strip()]
    if payload.default_cm_per_360 is not None and payload.default_cm_per_360 > 0:
        updates["default_cm_per_360"] = float(payload.default_cm_per_360)
    if payload.default_dpi is not None and payload.default_dpi > 0:
        updates["default_dpi"] = int(payload.default_dpi)
    if payload.smoothing_method in ("savgol", "butter"):
        updates["smoothing_method"] = payload.smoothing_method
    if payload.evxl_profile_url is not None:
        url = payload.evxl_profile_url.strip()
        # リンク表示のみ。evxl.app のプロフィールURL形式だけ受け付ける
        if url and not re.fullmatch(r"https://evxl\.app/u/[0-9]{1,20}/?", url):
            raise HTTPException(
                status_code=400,
                detail="evxl_profile_url は https://evxl.app/u/<SteamID> 形式で入力してください",
            )
        updates["evxl_profile_url"] = url
    for key in ("pad_width_cm", "pad_height_cm"):
        val = getattr(payload, key)
        if val is not None:
            if val < 0 or val > 200:
                raise HTTPException(status_code=400, detail=f"{key} は0〜200cmで入力してください")
            updates[key] = float(val)
    if payload.vrf_dir is not None:
        updates["vrf_dir"] = payload.vrf_dir.strip()
    if payload.vrf_parser_command is not None:
        cmd = payload.vrf_parser_command.strip()
        if cmd:
            try:
                build_parser_argv(cmd, Path("input.vrf"), Path("output"))
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"vrf_parser_command が不正です: {exc}",
                ) from exc
        updates["vrf_parser_command"] = cmd
    if payload.vrf_subject is not None:
        subj = payload.vrf_subject.strip()
        if subj and not is_valid_subject(subj):
            raise HTTPException(
                status_code=400,
                detail="vrf_subject はUUID形式で入力してください",
            )
        # 空送信は既存値を維持（APIでは平文を返さないため）。クリアは "clear"
        if subj == "clear":
            updates["vrf_subject"] = ""
        elif subj:
            updates["vrf_subject"] = subj
    save_settings(updates)
    return _masked_settings()


_vrf_import_lock = __import__("threading").Lock()


@app.post("/api/vrf/import")
def api_vrf_import() -> dict[str, Any]:
    """設定済みフォルダの .vrf を外部パーサー（別プロセス）で取り込む。

    パーサー未設定・失敗でも例外にせず status/errors で返す。
    """
    settings = load_settings()
    source_dir = str(settings.get("vrf_dir") or "").strip()
    if not source_dir:
        return {
            "status": "folder_not_configured",
            "imported": 0,
            "skipped_cached": 0,
            "failed": 0,
            "files_found": 0,
            "errors": [".vrfフォルダが未設定です。設定ドロワーで入力してください。"],
        }
    if not _vrf_import_lock.acquire(blocking=False):
        return {
            "status": "busy",
            "imported": 0,
            "skipped_cached": 0,
            "failed": 0,
            "files_found": 0,
            "errors": [".vrf取り込みが実行中です。完了後に再実行してください。"],
        }
    try:
        return import_vrf_folder(
            Path(source_dir),
            DATA_DIR / "vrf",
            str(settings.get("vrf_parser_command") or ""),
            str(settings.get("vrf_subject") or ""),
        )
    finally:
        _vrf_import_lock.release()


@app.get("/api/logger/status")
def get_logger_status() -> dict[str, Any]:
    return recorder.get_status()


@app.post("/api/logger/control")
def control_logger(payload: LoggerActionRequest) -> dict[str, Any]:
    try:
        if payload.action == "start_watch":
            recorder.start_watching()
            save_settings({"auto_watch_enabled": True})
        elif payload.action == "stop_watch":
            recorder.stop_watching()
            save_settings({"auto_watch_enabled": False})
        elif payload.action == "start_manual":
            recorder.start_manual_recording(app_name=payload.app_name)
        elif payload.action == "stop_manual":
            recorder.stop_recording()
        else:
            raise HTTPException(status_code=400, detail=f"不明なアクション: {payload.action}")
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return recorder.get_status()


@app.post("/api/maintenance/compress-raw-logs")
def api_compress_raw_logs() -> dict[str, Any]:
    """記録中でない古い .jsonl Rawログを .jsonl.gz へ一括圧縮し、DBのパス参照も更新する。"""
    res = compress_old_raw_logs(
        raw_dir=RAW_LOG_DIR,
        active_log_path=recorder.active_log_path,
        min_age_hours=0.0,
    )
    renamed = res.get("renamed_map") or {}
    if renamed:
        with db.connect() as conn:
            for old_p, new_p in renamed.items():
                conn.execute(
                    "UPDATE sessions SET raw_log_path = ? WHERE raw_log_path = ?",
                    (new_p, old_p),
                )
    return {
        "status": "ok",
        "compressed_count": res["compressed_count"],
        "saved_mb": res["saved_mb"],
    }


# ------------------------------------------------------------------
# KovaaK's Stats フォルダ自動スキャン＆監視 API
# ------------------------------------------------------------------
@app.get("/api/scanner/status")
def get_scanner_status() -> dict[str, Any]:
    return stats_watcher.get_status()


@app.post("/api/scanner/config")
def configure_scanner(payload: ScannerConfigRequest) -> dict[str, Any]:
    """KovaaK's Stats フォルダパスを設定・保存する（auto_detect時は自動検出）。"""
    target_dir = payload.stats_dir.strip()
    if payload.auto_detect or not target_dir:
        detected = detect_kovaaks_stats_dir()
        target_dir = str(detected) if detected else target_dir

    stats_watcher.set_stats_dir(target_dir)
    save_settings({"kovaaks_stats_dir": target_dir})
    return stats_watcher.get_status()


@app.post("/api/scanner/scan")
def trigger_scanner_scan() -> dict[str, Any]:
    """設定済みの KovaaK's Stats フォルダを即座にスキャンして増分取り込みを行う。"""
    if not stats_watcher.stats_dir:
        raise HTTPException(
            status_code=400,
            detail="KovaaK's Stats フォルダが設定されていません。パスを入力するか自動検出してください。",
        )
    summary = stats_watcher.scan_now()
    return {
        "status": "ok",
        "scan": summary.to_dict(),
        "scanner_status": stats_watcher.get_status(),
    }


@app.post("/api/scanner/watch")
def toggle_scanner_watch(payload: ScannerWatchRequest) -> dict[str, Any]:
    """KovaaK's Stats フォルダのバックグラウンド自動監視を ON/OFF する。"""
    if payload.enabled:
        if not stats_watcher.stats_dir:
            raise HTTPException(
                status_code=400,
                detail="先に KovaaK's Stats フォルダを設定してください。",
            )
        stats_watcher.start()
    else:
        stats_watcher.stop()
    save_settings({"auto_scan_enabled": payload.enabled})
    return stats_watcher.get_status()


# ------------------------------------------------------------------
# デモデータ生成 API（初回体験・検証用）
# ------------------------------------------------------------------
@app.post("/api/demo/seed")
def seed_demo_data() -> dict[str, Any]:
    """リアルなKovaaK's練習＋コンディション推移のデモデータを生成してDBに投入する。"""
    from scripts.generate_demo_data import populate_demo_database

    stats_info = populate_demo_database(db=db, clear_existing=False)
    return {"status": "ok", **stats_info}


@app.post("/api/demo/clear")
def clear_demo_data() -> dict[str, Any]:
    """デモデータ（sess_demo_*）のみを削除する（実データは保持）。"""
    result = db.delete_demo_data()
    return {"status": "ok", **result}
