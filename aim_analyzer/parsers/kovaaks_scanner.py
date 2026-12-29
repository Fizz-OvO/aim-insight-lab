"""KovaaK's Stats フォルダ自動スキャン＆バックグラウンド監視モジュール"""

from __future__ import annotations

import heapq
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from aim_analyzer.analysis.handcam_analysis import attach_handcam_to_events
from aim_analyzer.analysis.metrics import build_unified_events
from aim_analyzer.config import RAW_LOG_DIR, ensure_data_dirs
from aim_analyzer.db import AimDatabase
from aim_analyzer.logger.handcam import HANDCAM_LOG_DIR, load_handcam_jsonl
from aim_analyzer.logger.raw_io import load_raw_jsonl
from aim_analyzer.models import ConditionTags, SessionRecord
from aim_analyzer.parsers.kovaaks import (
    KovaaksParsedRun,
    match_raw_log_to_run,
    parse_kovaaks_csv,
)


@dataclass
class ScanSummary:
    """1回のフォルダスキャン結果サマリー"""

    stats_dir: str
    total_csv_found: int = 0
    imported_runs: int = 0
    skipped_existing: int = 0
    skipped_failed: int = 0
    deferred_recent: int = 0
    # 一時エラーで後ほど自動再試行すべき件数（パースI/O・DB登録・パーセンタイル再計算）
    retry_pending: int = 0
    matched_raw_runs: int = 0
    inserted_events: int = 0
    errors: list[str] = field(default_factory=list)
    scanned_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats_dir": self.stats_dir,
            "total_csv_found": self.total_csv_found,
            "imported_runs": self.imported_runs,
            "skipped_existing": self.skipped_existing,
            "skipped_failed": self.skipped_failed,
            "deferred_recent": self.deferred_recent,
            "retry_pending": self.retry_pending,
            "matched_raw_runs": self.matched_raw_runs,
            "inserted_events": self.inserted_events,
            "error_count": len(self.errors),
            "errors": self.errors[:10],
            "scanned_at_ms": self.scanned_at_ms,
        }


def _find_matching_raw_samples(
    run: KovaaksParsedRun,
    raw_log_dir: Path,
    sessions_cache: list[dict[str, Any]],
) -> tuple[Optional[str], list[dict[str, Any]]]:
    """
    ランの実行時刻に重なるセッション／Raw Input JSONL ログを自動探索して突合する。
    戻り値: (一致したsession_id または None, 該当区間のRaw Inputサンプル列)
    """
    run_start = run.started_at_ms
    run_end = int(run.started_at_ms + run.duration_sec * 1000)

    # 1) DB登録済みセッションのうち時刻が重なるものを優先チェック
    for sess in sessions_cache:
        s_start = int(sess.get("started_at_ms") or 0)
        s_end = int(sess.get("ended_at_ms") or (s_start + 4 * 3600 * 1000))
        raw_path_str = sess.get("raw_log_path")
        if not raw_path_str:
            continue
        if s_start - 10_000 <= run_start <= s_end + 10_000:
            p = Path(raw_path_str)
            if p.exists():
                samples = load_raw_jsonl(p)
                matched = match_raw_log_to_run(samples, run)
                if matched:
                    return str(sess["session_id"]), matched

    # 2) data/raw_logs 配下の未紐付けJSONL（.jsonl / .jsonl.gz）も更新時刻で候補絞り込みして探索
    if raw_log_dir.exists():
        cand_files = list(raw_log_dir.glob("*.jsonl")) + list(raw_log_dir.glob("*.jsonl.gz"))
        for p in sorted(cand_files, key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                mtime_ms = int(p.stat().st_mtime * 1000)
            except OSError:
                continue
            # ラン開始〜終了の前後4時間以内に更新されたファイルのみ検査
            if abs(mtime_ms - run_end) > 4 * 3600 * 1000:
                continue
            samples = load_raw_jsonl(p)
            matched = match_raw_log_to_run(samples, run)
            if matched:
                return None, matched

    return None, []


def _session_id_for_day(started_at_ms: int) -> str:
    """Raw Input未紐付けの過去CSVを日付単位のセッションへグルーピングするIDを生成する。"""
    day_str = time.strftime("%Y%m%d", time.localtime(started_at_ms / 1000.0))
    return f"sess_kovaaks_{day_str}"


def scan_kovaaks_stats_folder(
    stats_dir: Path | str,
    db: AimDatabase,
    raw_log_dir: Path | None = None,
    max_files: int = 500,
    min_file_age_sec: float = 0.0,
    failed_file_sigs: Optional[dict[str, tuple[int, int]]] = None,
    transient_backoff: Optional[dict[str, float]] = None,
    pending_percentiles: Optional[dict[str, float]] = None,
) -> ScanSummary:
    """
    指定された KovaaK's Stats フォルダ内の `*Stats.csv` をスキャンし、
    未取り込みのランを増分インポートする。
    同時刻の Raw Input ログが見つかれば自動で9指標イベントまで解析・登録する。
    """
    ensure_data_dirs()
    folder = Path(stats_dir)
    raw_dir = raw_log_dir or RAW_LOG_DIR
    summary = ScanSummary(stats_dir=str(folder))

    if not folder.exists() or not folder.is_dir():
        summary.errors.append(f"フォルダが存在しません: {folder}")
        return summary

    # 既存の csv_path / run_id のみを軽量取得して重複取り込みを回避
    # DB一時障害でスキャン全体が例外伝播して要約が失われないよう、エラーとして記録して返す
    try:
        existing_run_ids, existing_paths = db.list_imported_run_keys()
    except Exception as exc:
        summary.errors.append(f"DB読み込み失敗: {exc}")
        summary.retry_pending += 1
        return summary

    all_csv = sorted(
        folder.glob("*Stats.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    summary.total_csv_found = len(all_csv)

    # 未取り込みファイルだけを抽出してからバッチ上限 max_files を適用
    now_sec = time.time()
    pending_csv: list[Path] = []
    for p in all_csv:
        resolved_key = str(p.resolve()).lower()
        if resolved_key in existing_paths:
            summary.skipped_existing += 1
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if failed_file_sigs is not None:
            prev_sig = failed_file_sigs.get(resolved_key)
            if prev_sig == (st.st_mtime_ns, st.st_size):
                # 同一サイズ・更新時刻で既にパース失敗済みの壊れたCSVは隔離スキップ（更新または手動スキャンで再試行）
                summary.skipped_failed += 1
                continue
        if transient_backoff is not None:
            retry_after = transient_backoff.get(resolved_key, 0.0)
            if now_sec < retry_after:
                summary.deferred_recent += 1
                continue
        if min_file_age_sec > 0.0 and (now_sec - st.st_mtime) < min_file_age_sec:
            summary.deferred_recent += 1
            continue
        pending_csv.append(p)
        if len(pending_csv) >= max_files:
            break

    try:
        sessions_cache = db.list_sessions(limit=200)
    except Exception as exc:
        summary.errors.append(f"DB読み込み失敗: {exc}")
        summary.retry_pending += 1
        return summary
    touched_scenarios: set[str] = set()

    for csv_path in reversed(pending_csv):
        resolved_key = str(csv_path.resolve()).lower()
        try:
            cst = csv_path.stat()
            file_sig = (cst.st_mtime_ns, cst.st_size)
        except OSError:
            file_sig = None
        try:
            parsed = parse_kovaaks_csv(csv_path)
        except (FileNotFoundError, IsADirectoryError):
            # スキャン中に消えたファイル・CSV名のディレクトリは再試行対象にしない
            continue
        except OSError as exc:
            # ファイルロック・書き込み途中・権限等の一時的なI/O失敗は恒常隔離せず
            # 60秒クールダウン後に自動再試行する（内容自体の壊れは下の隔離へ）
            summary.errors.append(f"{csv_path.name}: {exc}")
            summary.retry_pending += 1
            if transient_backoff is not None:
                transient_backoff[resolved_key] = time.time() + 60.0
            continue
        except Exception as exc:
            summary.errors.append(f"{csv_path.name}: {exc}")
            if failed_file_sigs is not None and file_sig is not None:
                failed_file_sigs[resolved_key] = file_sig
            continue
        if failed_file_sigs is not None:
            failed_file_sigs.pop(resolved_key, None)

        if parsed.run_id in existing_run_ids:
            summary.skipped_existing += 1
            continue

        # Raw突合〜セッション構築〜イベント生成〜DB登録を単一try＆単一トランザクションで原子的に実行
        try:
            matched_sid, raw_samples = _find_matching_raw_samples(
                parsed, raw_dir, sessions_cache
            )
            session_id = matched_sid or _session_id_for_day(parsed.started_at_ms)

            sess_existing = db.get_session(session_id)
            new_session_rec: Optional[SessionRecord] = None
            if sess_existing:
                sess_start_ms = min(int(sess_existing["started_at_ms"]), parsed.started_at_ms)
                tags = ConditionTags.from_dict(sess_existing["tags"])
            else:
                sess_start_ms = parsed.started_at_ms
                tags = ConditionTags()
                new_session_rec = SessionRecord(
                    session_id=session_id,
                    source="aim_trainer",
                    app_name="kovaaks",
                    started_at_ms=sess_start_ms,
                    ended_at_ms=int(parsed.started_at_ms + parsed.duration_sec * 1000),
                    tags=tags,
                )

            events = []
            if raw_samples:
                events = build_unified_events(
                    raw_samples=raw_samples,
                    session_id=session_id,
                    session_start_ms=sess_start_ms,
                    scenario=parsed.scenario,
                    source="aim_trainer",
                    tags=tags,
                    kovaaks_run=parsed,
                )
                hc_path = HANDCAM_LOG_DIR / f"{session_id}.jsonl"
                hc_samples: list[dict[str, Any]] = []
                if hc_path.exists():
                    hc_samples = load_handcam_jsonl(hc_path)
                elif HANDCAM_LOG_DIR.exists():
                    run_start = parsed.started_at_ms
                    run_end = int(parsed.started_at_ms + parsed.duration_sec * 1000)
                    for cand in sorted(HANDCAM_LOG_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:5]:
                        s_list = load_handcam_jsonl(cand)
                        if not s_list:
                            continue
                        t0, t1 = int(s_list[0].get("t", 0)), int(s_list[-1].get("t", 0))
                        if t0 <= run_end + 5000 and t1 >= run_start - 5000:
                            hc_samples = s_list
                            break
                if hc_samples:
                    attach_handcam_to_events(
                        events, hc_samples, raw_samples=raw_samples
                    )
            inserted = db.upsert_run_with_events(
                parsed.to_run_record(session_id),
                events,
                session=new_session_rec,
            )
            if new_session_rec is not None:
                sessions_cache = db.list_sessions(limit=200)
        except Exception as exc:
            summary.errors.append(f"{csv_path.name}: {exc}")
            summary.retry_pending += 1
            # Raw突合・DB登録等の一時エラーは恒常隔離せず60秒クールダウン後に自動再試行
            if transient_backoff is not None:
                transient_backoff[resolved_key] = time.time() + 60.0
            continue

        if failed_file_sigs is not None:
            failed_file_sigs.pop(resolved_key, None)
        if transient_backoff is not None:
            transient_backoff.pop(resolved_key, None)
        existing_run_ids.add(parsed.run_id)
        existing_paths.add(resolved_key)
        summary.imported_runs += 1
        touched_scenarios.add(parsed.scenario)
        if inserted > 0:
            summary.matched_raw_runs += 1
            summary.inserted_events += inserted

    # 更新があったシナリオ＋前回再計算に失敗したシナリオのスコアパーセンタイルを一括再計算。
    # 失敗しても要約を失わず、pending_percentiles に残して次回スキャンで再試行する
    # （取り込み済みランは skipped_existing になるため、保持しないと二度と再計算されない）。
    now_sec = time.time()
    due_scenarios = set(touched_scenarios)
    if pending_percentiles is not None:
        due_scenarios.update(
            sc for sc, retry_after in pending_percentiles.items() if now_sec >= retry_after
        )
    for sc in sorted(due_scenarios):
        try:
            db.recompute_percentiles(sc)
        except Exception as exc:
            summary.errors.append(f"パーセンタイル再計算失敗 ({sc}): {exc}")
            if pending_percentiles is not None:
                pending_percentiles[sc] = time.time() + 60.0
            else:
                summary.retry_pending += 1
        else:
            if pending_percentiles is not None:
                pending_percentiles.pop(sc, None)
    if pending_percentiles:
        # backoff未到来で今回処理しなかった分も再試行待ちとして数える。
        # 数えないとウォッチャーが署名を確定し、自動再計算が二度と走らなくなる
        summary.retry_pending += len(pending_percentiles)

    return summary


class KovaaksFolderWatcher:
    """
    KovaaK's の stats フォルダをバックグラウンドで定期スキャンし、
    新しい Stats CSV が生成されたら自動取り込みするウォッチャー。
    """

    def __init__(
        self,
        db: AimDatabase,
        stats_dir: str = "",
        poll_interval_sec: float = 5.0,
        on_scan: Optional[Callable[[ScanSummary], None]] = None,
    ) -> None:
        self.db = db
        self.stats_dir = stats_dir
        self.poll_interval_sec = max(2.0, poll_interval_sec)
        self.on_scan = on_scan

        self._watching = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._last_summary: Optional[ScanSummary] = None
        self._last_dir_sig: Optional[tuple[Any, ...]] = None
        self._failed_file_sigs: dict[str, tuple[int, int]] = {}
        self._transient_backoff: dict[str, float] = {}
        # パーセンタイル再計算に失敗したシナリオ -> 再試行可能時刻
        self._pending_percentiles: dict[str, float] = {}

    @property
    def is_watching(self) -> bool:
        return self._watching

    def set_stats_dir(self, stats_dir: str) -> None:
        with self._lock:
            self.stats_dir = stats_dir.strip()

    def scan_now(self, min_file_age_sec: float = 0.0, retry_failed: bool = True) -> ScanSummary:
        """手動または即時に1回スキャンを実行する（同時実行は排他制御）。"""
        with self._scan_lock:
            with self._lock:
                target = self.stats_dir
            if retry_failed:
                self._failed_file_sigs.clear()
                self._transient_backoff.clear()
                # 手動スキャンではパーセンタイル再計算のクールダウンも解除して即時再試行
                for sc in self._pending_percentiles:
                    self._pending_percentiles[sc] = 0.0
                self._last_dir_sig = None
            summary = scan_kovaaks_stats_folder(
                target,
                db=self.db,
                min_file_age_sec=min_file_age_sec,
                failed_file_sigs=self._failed_file_sigs,
                transient_backoff=self._transient_backoff,
                pending_percentiles=self._pending_percentiles,
            )
            self._last_summary = summary
            if self.on_scan:
                self.on_scan(summary)
            return summary

    def start(self) -> None:
        if self._watching:
            return
        self._watching = True
        self._thread = threading.Thread(
            target=self._loop, name="KovaaksStatsWatcher", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._watching = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _dir_signature(self, target: str) -> Optional[tuple[Any, ...]]:
        p = Path(target)
        if not p.is_dir():
            return None
        try:
            st = p.stat()
            top_heap: list[tuple[int, int, str]] = []
            cnt = 0
            # os.scandir + サイズ3最小ヒープで全件ソートを避け O(N) 時間・O(1) メモリで最新3件を抽出
            with os.scandir(p) as it:
                for entry in it:
                    if not entry.name.endswith("Stats.csv"):
                        continue
                    cnt += 1
                    try:
                        cst = entry.stat()
                        item = (cst.st_mtime_ns, cst.st_size, entry.name)
                    except OSError:
                        continue
                    if len(top_heap) < 3:
                        heapq.heappush(top_heap, item)
                    elif item > top_heap[0]:
                        heapq.heappushpop(top_heap, item)
            top3 = tuple(sorted(top_heap, reverse=True))
            return (str(p.resolve()), st.st_mtime_ns, cnt, top3)
        except OSError:
            return None

    def _loop(self) -> None:
        while self._watching:
            if self.stats_dir:
                try:
                    sig = self._dir_signature(self.stats_dir)
                    if sig is not None and sig != self._last_dir_sig:
                        summary = self.scan_now(min_file_age_sec=1.5, retry_failed=False)
                        # 待機中CSVや一時エラー再試行待ちが無ければ署名を確定（恒常パースエラーは隔離済み）。
                        # retry_pending がある間は署名を確定せず、次ポーリングで再スキャンして
                        # backoff 経過後に自動再試行する。
                        if summary.deferred_recent == 0 and summary.retry_pending == 0:
                            self._last_dir_sig = sig
                except Exception as exc:
                    print(f"[KovaaksFolderWatcher] スキャンエラー: {exc}", flush=True)
            # 停止レスポンスを良くするため 0.5 秒刻みで待機
            steps = max(1, int(self.poll_interval_sec / 0.5))
            for _ in range(steps):
                if not self._watching:
                    break
                time.sleep(0.5)

    def get_status(self) -> dict[str, Any]:
        folder_exists = bool(self.stats_dir and Path(self.stats_dir).is_dir())
        return {
            "watching": self._watching,
            "stats_dir": self.stats_dir,
            "folder_exists": folder_exists,
            "poll_interval_sec": self.poll_interval_sec,
            "last_scan": self._last_summary.to_dict() if self._last_summary else None,
        }
