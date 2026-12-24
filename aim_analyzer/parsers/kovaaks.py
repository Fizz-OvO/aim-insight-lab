"""KovaaK's Stats CSV パーサー＆Raw Inputタイムスタンプ突合モジュール"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from aim_analyzer.models import ConditionTags, RunRecord


@dataclass
class KovaaksKillRow:
    """KovaaK's CSV の 1キル詳細行"""

    kill_num: int
    timestamp_sec: float  # ラン内の経過秒または HH:MM:SS.mmm
    bot: str
    weapon: str
    ttk_ms: float
    shots: int
    hits: int
    accuracy: float


@dataclass
class KovaaksParsedRun:
    """KovaaK's Stats CSV のパース結果"""

    run_id: str
    scenario: str
    started_at_ms: int
    duration_sec: float
    score: float
    kills: int
    accuracy: Optional[float]
    avg_ttk_ms: Optional[float]
    csv_path: str
    kill_rows: list[KovaaksKillRow] = field(default_factory=list)
    summary_raw: dict[str, str] = field(default_factory=dict)

    def to_run_record(self, session_id: str) -> RunRecord:
        return RunRecord(
            run_id=self.run_id,
            session_id=session_id,
            source="aim_trainer",
            scenario=self.scenario,
            started_at_ms=self.started_at_ms,
            duration_sec=self.duration_sec,
            score=self.score,
            accuracy=self.accuracy,
            avg_ttk_ms=self.avg_ttk_ms,
            kills=self.kills,
            csv_path=self.csv_path,
            extra={
                "kill_count_rows": len(self.kill_rows),
                "summary": self.summary_raw,
            },
        )


# ファイル名パターン例:
# "1wall 6targets small - Challenge - 2026.12.24-16.05.12 Stats.csv"
_FILENAME_RE = re.compile(
    r"^(?P<scenario>.+?)\s*-\s*(?P<mode>[^-]+?)\s*-\s*"
    r"(?P<dt>\d{4}\.\d{2}\.\d{2}-\d{2}\.\d{2}\.\d{2})\s*Stats\.csv$",
    re.IGNORECASE,
)


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    cleaned = value.strip().replace("%", "").replace("s", "")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_int(value: str | None, default: int = 0) -> int:
    try:
        return int(float((value or "").strip()))
    except ValueError:
        return default


def _parse_hms_to_sec(text: str) -> float:
    """'HH:MM:SS.mmm' または秒数文字列を秒(float)に変換する。"""
    text = text.strip()
    if ":" in text:
        parts = text.split(":")
        try:
            if len(parts) == 3:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            if len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
        except ValueError:
            return 0.0
    return _parse_float(text, 0.0)


def _read_csv_text(path: Path) -> str:
    """KovaaK's CSV の文字コード（UTF-16 LE/BE・UTF-8 BOM・UTF-8・CP932）を自動判定して読み込む。"""
    raw = path.read_bytes()
    # BOM 判定（クロスヘア名等に非ASCII文字があると KovaaK's は UTF-16 LE で出力する）
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    # BOM なしの UTF-16 検出（先頭周辺に NUL バイトが多く含まれる場合）
    head = raw[:256]
    if b"\x00" in head:
        try:
            return raw.decode("utf-16-le", errors="replace")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_kovaaks_csv(csv_path: Path | str) -> KovaaksParsedRun:
    """KovaaK's の Stats CSV を読み込み、ランサマリーとキル一覧を抽出する。"""
    path = Path(csv_path)
    text = _read_csv_text(path)
    lines = text.splitlines()

    # ファイル名からシナリオ名・実行日時を推定
    scenario_from_name = path.stem
    dt_from_name: Optional[datetime] = None
    match = _FILENAME_RE.match(path.name)
    if match:
        scenario_from_name = match.group("scenario").strip()
        try:
            dt_from_name = datetime.strptime(match.group("dt"), "%Y.%m.%d-%H.%M.%S")
        except ValueError:
            dt_from_name = None

    kill_rows: list[KovaaksKillRow] = []
    summary_raw: dict[str, str] = {}

    # 1) キルテーブルと 2) サマリーKVブロックを分離してパース
    reader = csv.reader(lines)
    header: Optional[list[str]] = None
    in_kill_table = False

    for row in reader:
        if not row or all(not c.strip() for c in row):
            in_kill_table = False
            continue

        first_cell = row[0].strip()

        # キルテーブルヘッダー検出
        if first_cell.lower().startswith("kill #") or first_cell.lower() == "kill":
            header = [c.strip().lower() for c in row]
            in_kill_table = True
            continue

        # サマリーKV行（例: "Score:,112.5" や "Scenario:,1wall 6targets small"）
        if first_cell.endswith(":") and len(row) >= 2:
            in_kill_table = False
            key = first_cell[:-1].strip()
            val = row[1].strip()
            summary_raw[key] = val
            continue

        if in_kill_table and header:
            col_map = {
                header[i]: row[i].strip() if i < len(row) else ""
                for i in range(len(header))
            }
            kill_num = _parse_int(col_map.get("kill #") or col_map.get("kill"), len(kill_rows) + 1)
            ts_sec = _parse_hms_to_sec(col_map.get("timestamp", "0"))
            ttk_raw = _parse_float(col_map.get("ttk"), 0.0)
            # KovaaK's の TTK は通常秒単位（例: 0.482s）。10未満なら秒とみなしてms変換
            ttk_ms = ttk_raw * 1000.0 if 0 < ttk_raw < 20.0 else ttk_raw
            shots = _parse_int(col_map.get("shots"), 0)
            hits = _parse_int(col_map.get("hits"), 0)
            acc = _parse_float(col_map.get("accuracy"), (hits / shots) if shots > 0 else 0.0)
            if acc > 1.0:
                acc = acc / 100.0

            kill_rows.append(
                KovaaksKillRow(
                    kill_num=kill_num,
                    timestamp_sec=ts_sec,
                    bot=col_map.get("bot", ""),
                    weapon=col_map.get("weapon", ""),
                    ttk_ms=round(ttk_ms, 2),
                    shots=shots,
                    hits=hits,
                    accuracy=round(acc, 4),
                )
            )

    # サマリー値の抽出
    scenario = summary_raw.get("Scenario") or scenario_from_name
    score = _parse_float(summary_raw.get("Score"), 0.0)
    kills = _parse_int(summary_raw.get("Kills"), len(kill_rows))
    fight_time = _parse_float(summary_raw.get("Fight Time"), 60.0)
    if fight_time <= 0:
        fight_time = 60.0

    # 命中率（Damage Done / Possible -> Hit/Miss Count -> キル行の順で算出）
    dmg_done = _parse_float(summary_raw.get("Damage Done"), 0.0)
    dmg_poss = _parse_float(summary_raw.get("Damage Possible"), 0.0)
    hit_cnt = _parse_int(summary_raw.get("Hit Count"), 0)
    miss_cnt = _parse_int(summary_raw.get("Miss Count"), 0)
    accuracy: Optional[float] = None
    if dmg_poss > 0:
        accuracy = round(min(1.0, dmg_done / dmg_poss), 4)
    elif (hit_cnt + miss_cnt) > 0:
        accuracy = round(hit_cnt / (hit_cnt + miss_cnt), 4)
    elif kill_rows:
        total_shots = sum(k.shots for k in kill_rows)
        total_hits = sum(k.hits for k in kill_rows)
        if total_shots > 0:
            accuracy = round(total_hits / total_shots, 4)

    # 平均TTK
    avg_ttk_ms: Optional[float] = None
    if "Avg TTK" in summary_raw:
        raw_ttk = _parse_float(summary_raw["Avg TTK"], 0.0)
        avg_ttk_ms = round(raw_ttk * 1000.0 if 0 < raw_ttk < 20.0 else raw_ttk, 2)
    elif kill_rows:
        ttks = [k.ttk_ms for k in kill_rows if k.ttk_ms > 0]
        if ttks:
            avg_ttk_ms = round(sum(ttks) / len(ttks), 2)

    # 開始時刻（ミリ秒エポック）と実プレイ時間
    # KovaaK's のファイル名日時は「ラン終了時刻」のため、Challenge Start または end - duration から算出する
    # また 1w6ts 等のワンショットクリック系では Fight Time が数秒しか出ないため、
    # Challenge Start〜終了時刻および最終キル時刻から実プレイ時間を補完する
    actual_duration_sec = fight_time
    if dt_from_name:
        end_dt = dt_from_name
        challenge_start_str = summary_raw.get("Challenge Start", "").strip()
        if challenge_start_str and ":" in challenge_start_str:
            try:
                cs_sec = _parse_hms_to_sec(challenge_start_str)
                h = int(cs_sec // 3600) % 24
                m = int((cs_sec % 3600) // 60)
                s_float = cs_sec % 60.0
                sec_i = int(s_float)
                micro_i = int(round((s_float - sec_i) * 1_000_000)) % 1_000_000
                start_dt = end_dt.replace(hour=h, minute=m, second=sec_i, microsecond=micro_i)
                # 日付をまたいだ場合（例: 23:59開始 -> 00:00終了）の補正
                if start_dt > end_dt:
                    from datetime import timedelta

                    start_dt = start_dt - timedelta(days=1)
                started_at_ms = int(start_dt.timestamp() * 1000)
                span_sec = (end_dt - start_dt).total_seconds()
                if 5.0 <= span_sec <= 600.0 and span_sec > actual_duration_sec:
                    actual_duration_sec = span_sec
                if kill_rows:
                    last_kill_sec = kill_rows[-1].timestamp_sec
                    kill_span = last_kill_sec - cs_sec
                    if kill_span < 0:
                        kill_span += 86400.0
                    if 5.0 <= kill_span <= 600.0 and kill_span > actual_duration_sec:
                        actual_duration_sec = kill_span + 0.5
            except ValueError:
                started_at_ms = int(end_dt.timestamp() * 1000 - fight_time * 1000)
        else:
            started_at_ms = int(end_dt.timestamp() * 1000 - fight_time * 1000)
    else:
        started_at_ms = int(path.stat().st_mtime * 1000 - fight_time * 1000)

    # 一意な run_id を決定論的に生成
    uid_src = f"{path.name}:{started_at_ms}:{score}"
    run_id = "run_" + hashlib.sha1(uid_src.encode("utf-8")).hexdigest()[:12]

    return KovaaksParsedRun(
        run_id=run_id,
        scenario=scenario,
        started_at_ms=started_at_ms,
        duration_sec=round(actual_duration_sec, 3),
        score=round(score, 3),
        kills=kills,
        accuracy=accuracy,
        avg_ttk_ms=avg_ttk_ms,
        csv_path=str(path),
        kill_rows=kill_rows,
        summary_raw=summary_raw,
    )


def match_raw_log_to_run(
    raw_samples: list[dict[str, Any]],
    run: KovaaksParsedRun,
    clip_start_ms: int = 500,
    clip_end_ms: int = 500,
) -> list[dict[str, Any]]:
    """
    Raw Inputサンプル列から、KovaaK's ランの有効プレイ区間（開始+0.5s〜終了-0.5s）をクリッピング抽出する。
    リザルト画面や即リトライ時のメニュー操作ノイズを除外する。
    極端に短いラン（3秒未満）の場合はクリッピング幅を安全に縮小する。
    """
    run_dur_ms = int(run.duration_sec * 1000)
    if run_dur_ms < 3000:
        c_start = min(clip_start_ms, run_dur_ms // 6)
        c_end = min(clip_end_ms, run_dur_ms // 6)
    else:
        c_start = clip_start_ms
        c_end = clip_end_ms

    start_ms = run.started_at_ms + c_start
    end_ms = run.started_at_ms + run_dur_ms - c_end
    if end_ms <= start_ms:
        start_ms = run.started_at_ms
        end_ms = run.started_at_ms + run_dur_ms
    return [s for s in raw_samples if start_ms <= s.get("t", 0) <= end_ms]
