"""ユーザー設定の永続化モジュール（data/settings.json）"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from aim_analyzer.config import DATA_DIR, DEFAULT_KOVAAKS_STATS_DIRS, ensure_data_dirs

SETTINGS_PATH = DATA_DIR / "settings.json"


def _parse_steam_library_paths() -> list[Path]:
    """Steam の libraryfolders.vdf から全ライブラリの KovaaK's stats パス候補を抽出する。"""
    vdf_candidates = [
        Path(r"C:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf"),
        Path(r"C:\Program Files\Steam\steamapps\libraryfolders.vdf"),
    ]
    found_dirs: list[Path] = []
    path_re = re.compile(r'"path"\s+"([^"]+)"', re.IGNORECASE)

    for vdf in vdf_candidates:
        if not vdf.exists():
            continue
        try:
            content = vdf.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in path_re.finditer(content):
            raw_lib = match.group(1).replace("\\\\", "\\")
            stats_dir = (
                Path(raw_lib)
                / "steamapps"
                / "common"
                / "FPSAimTrainer"
                / "FPSAimTrainer"
                / "stats"
            )
            if stats_dir not in found_dirs:
                found_dirs.append(stats_dir)
    return found_dirs


def detect_kovaaks_stats_dir() -> Optional[Path]:
    """ローカル環境から実在する KovaaK's の stats フォルダを自動検出する。"""
    candidates: list[Path] = []
    for p in _parse_steam_library_paths() + list(DEFAULT_KOVAAKS_STATS_DIRS):
        if p not in candidates:
            candidates.append(p)

    for cand in candidates:
        try:
            if cand.exists() and cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def load_settings() -> dict[str, Any]:
    """保存済み設定を読み込む。未設定の項目は自動検出値で補完する。"""
    ensure_data_dirs()
    data: dict[str, Any] = {}
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}

    if not data.get("kovaaks_stats_dir"):
        detected = detect_kovaaks_stats_dir()
        data["kovaaks_stats_dir"] = str(detected) if detected else ""

    data.setdefault("auto_scan_enabled", False)
    data.setdefault("auto_watch_enabled", False)
    data.setdefault("scan_interval_sec", 5.0)
    # Phase 1: 射撃トリガー・既定感度・平滑化方式
    data.setdefault("fire_triggers", ["LMB"])
    data.setdefault("default_cm_per_360", 40.0)
    data.setdefault("default_dpi", 800)
    data.setdefault("smoothing_method", "savgol")
    # evxlプロフィールURL（リンク表示のみ。スクレイピングはしない）
    data.setdefault("evxl_profile_url", "")
    # マウスパッド実寸（cm）。0は未設定（使用域のcm換算に使う）
    data.setdefault("pad_width_cm", 0)
    data.setdefault("pad_height_cm", 0)
    # .vrf連携: フォルダ・外部パーサーコマンド・本人subject（UUID）
    data.setdefault("vrf_dir", "")
    data.setdefault("vrf_parser_command", "")
    data.setdefault("vrf_subject", "")
    return data


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """設定を更新して data/settings.json に保存する。"""
    current = load_settings()
    current.update(updates)
    ensure_data_dirs()
    SETTINGS_PATH.write_text(
        json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return current
