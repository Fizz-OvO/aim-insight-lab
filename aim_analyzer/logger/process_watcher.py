"""対象プロセス自動監視＆Raw Inputロガー自動制御モジュール"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import psutil

from aim_analyzer.config import RAW_LOG_DIR, WATCH_TARGETS, ensure_data_dirs
from aim_analyzer.db import AimDatabase
from aim_analyzer.logger.raw_input import RawInputLogger
from aim_analyzer.models import ConditionTags, SessionRecord


def detect_running_target(
    targets: dict[str, list[str]] = WATCH_TARGETS,
) -> Optional[str]:
    """現在起動中の監視対象アプリ名（'kovaaks' / 'valorant' 等）を返す。"""
    exe_to_app: dict[str, str] = {}
    for app, exes in targets.items():
        for exe in exes:
            exe_to_app[exe.lower()] = app

    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in exe_to_app:
                return exe_to_app[name]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


class ProcessAutoRecorder:
    """
    KovaaK's や VALORANT の起動・終了を自動検知し、
    RawInputLogger の開始・停止と SQLite セッション登録を自動化するコントローラ。
    """

    def __init__(
        self,
        db: Optional[AimDatabase] = None,
        poll_interval_sec: float = 2.0,
        on_status_change: Optional[Callable[[str, Optional[str]], None]] = None,
        on_raw_event: Optional[Callable[[dict[str, object]], None]] = None,
    ) -> None:
        ensure_data_dirs()
        self.db = db or AimDatabase()
        self.poll_interval_sec = poll_interval_sec
        self.on_status_change = on_status_change
        self.on_raw_event = on_raw_event

        self._watching = False
        self._watch_thread: Optional[threading.Thread] = None
        self._logger: Optional[RawInputLogger] = None
        self._active_session: Optional[SessionRecord] = None

    @property
    def is_recording(self) -> bool:
        return self._logger is not None and self._logger.is_running

    @property
    def active_session_id(self) -> Optional[str]:
        return self._active_session.session_id if self._active_session else None

    @property
    def active_app(self) -> Optional[str]:
        return self._active_session.app_name if self._active_session else None

    @property
    def active_log_path(self) -> Optional[str]:
        return self._active_session.raw_log_path if self._active_session else None

    def start_manual_recording(self, app_name: str = "kovaaks") -> SessionRecord:
        """プロセス検知を待たずに手動でRaw Input記録を開始する。"""
        if self.is_recording and self._active_session:
            return self._active_session

        now_ms = int(time.time() * 1000)
        ts_str = time.strftime("%Y%m%d_%H%M%S")
        session_id = f"sess_{app_name}_{ts_str}"
        source = "valorant_match" if app_name == "valorant" else "aim_trainer"
        log_path = RAW_LOG_DIR / f"{session_id}.jsonl"

        session = SessionRecord(
            session_id=session_id,
            source=source,
            app_name=app_name,
            started_at_ms=now_ms,
            tags=ConditionTags(),
            raw_log_path=str(log_path),
        )
        self.db.upsert_session(session)

        self._logger = RawInputLogger(output_path=log_path, on_event=self.on_raw_event)
        self._logger.start()
        self._active_session = session

        if self.on_status_change:
            self.on_status_change("recording", session_id)
        return session

    def stop_recording(self) -> Optional[SessionRecord]:
        """現在の記録を停止し、セッション終了時刻をDBに保存する。"""
        if not self._logger or not self._active_session:
            return None

        self._logger.stop()
        self._active_session.ended_at_ms = int(time.time() * 1000)
        self.db.upsert_session(self._active_session)
        finished = self._active_session

        self._logger = None
        self._active_session = None
        if self.on_status_change:
            self.on_status_change("idle", finished.session_id)
        return finished

    def start_watching(self) -> None:
        """バックグラウンドで対象プロセスの起動/終了監視を開始する。"""
        if self._watching:
            return
        self._watching = True
        self._watch_thread = threading.Thread(
            target=self._watch_loop, name="ProcessWatcher", daemon=True
        )
        self._watch_thread.start()

    def stop_watching(self) -> None:
        """監視を終了し、記録中であれば安全に停止する。"""
        self._watching = False
        if self._watch_thread and self._watch_thread.is_alive():
            self._watch_thread.join(timeout=3.0)
        if self.is_recording:
            self.stop_recording()

    def _watch_loop(self) -> None:
        while self._watching:
            detected = detect_running_target()
            if detected and not self.is_recording:
                self.start_manual_recording(app_name=detected)
            elif not detected and self.is_recording:
                self.stop_recording()
            time.sleep(self.poll_interval_sec)

    def get_status(self) -> dict[str, object]:
        return {
            "watching": self._watching,
            "recording": self.is_recording,
            "active_app": self.active_app,
            "active_session_id": self.active_session_id,
            "event_count": self._logger.event_count if self._logger else 0,
        }
