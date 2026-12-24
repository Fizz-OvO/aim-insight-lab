"""SQLite データベース操作層（統一イベント・セッション・ラン管理）"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from aim_analyzer.config import DB_PATH, ensure_data_dirs
from aim_analyzer.models import (
    ConditionTags,
    EventContext,
    EventMeta,
    EventOutcome,
    InputMetrics,
    RunRecord,
    SessionRecord,
    UnifiedAimEvent,
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    app_name TEXT NOT NULL,
    started_at_ms INTEGER NOT NULL,
    ended_at_ms INTEGER,
    tags_json TEXT NOT NULL,
    raw_log_path TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    source TEXT NOT NULL,
    scenario TEXT NOT NULL,
    started_at_ms INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    score REAL NOT NULL,
    accuracy REAL,
    avg_ttk_ms REAL,
    kills INTEGER,
    score_percentile REAL,
    csv_path TEXT,
    extra_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT,
    session_id TEXT NOT NULL,
    source TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    elapsed_min REAL NOT NULL,
    scenario TEXT NOT NULL,
    -- 検索・集計高速化用の主要指標カラム
    direction_deg REAL,
    direction_sector TEXT,
    path_efficiency REAL,
    peak_velocity REAL,
    overshoot_px REAL,
    undershoot_px REAL,
    overshoot_ratio REAL,
    undershoot_ratio REAL,
    micro_correction_ms REAL,
    reversal_count INTEGER,
    jerk_rms REAL,
    on_shot_drift_px REAL,
    on_shot_drift_deg REAL,
    confirm_time_ms REAL,
    reversal_latency_ms REAL,
    tracking_velocity_sd REAL,
    total_distance_px REAL,
    total_duration_ms REAL,
    -- 結果・状況カラム
    hit INTEGER,
    ttk_ms REAL,
    run_score REAL,
    run_score_percentile REAL,
    -- 拡張フィールド＆軌跡JSON
    tags_json TEXT NOT NULL,
    context_json TEXT NOT NULL,
    trajectory_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE TABLE IF NOT EXISTS milestones (
    milestone_id TEXT PRIMARY KEY,
    date_ms INTEGER NOT NULL,
    category TEXT NOT NULL,
    label TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS idx_events_scenario ON events(scenario);
CREATE INDEX IF NOT EXISTS idx_events_source ON events(source);
CREATE INDEX IF NOT EXISTS idx_runs_scenario ON runs(scenario);
"""


class AimDatabase:
    """SQLite を用いた統一イベントストレージ"""

    def __init__(self, db_path: Path | str | None = None) -> None:
        ensure_data_dirs()
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """テーブルとインデックスを初期化し、既存DBへ安全にカラムマイグレーションを行う。"""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_schema(conn)

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """既存テーブルを破壊せずに不足カラムを ALTER TABLE で追加する。"""
        existing_ev_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(events)").fetchall()
        }
        phase1_ev_columns = {
            "cm_per_360": "REAL",
            "dpi": "INTEGER",
            "peak_velocity_deg": "REAL",
            "jerk_rms_deg": "REAL",
            "overshoot_deg": "REAL",
            "undershoot_deg": "REAL",
            "total_distance_deg": "REAL",
            "on_shot_drift_dynamic": "REAL",
        }
        for col_name, col_type in phase1_ev_columns.items():
            if col_name not in existing_ev_cols:
                conn.execute(f"ALTER TABLE events ADD COLUMN {col_name} {col_type}")

    def backup_db(self, suffix: str = "bak") -> Optional[Path]:
        """既存SQLiteファイルの安全なバックアップを作成する。"""
        if not self.db_path.exists():
            return None
        backup_path = self.db_path.with_suffix(f".db.{suffix}")
        shutil.copy2(self.db_path, backup_path)
        return backup_path

    # ------------------------------------------------------------------
    # セッション操作
    # ------------------------------------------------------------------
    def upsert_session(self, session: SessionRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, source, app_name, started_at_ms, ended_at_ms, tags_json, raw_log_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    ended_at_ms = COALESCE(excluded.ended_at_ms, sessions.ended_at_ms),
                    tags_json = excluded.tags_json,
                    raw_log_path = COALESCE(excluded.raw_log_path, sessions.raw_log_path)
                """,
                (
                    session.session_id,
                    session.source,
                    session.app_name,
                    session.started_at_ms,
                    session.ended_at_ms,
                    json.dumps(session.tags.to_dict(), ensure_ascii=False),
                    session.raw_log_path,
                ),
            )

    def update_session_tags(self, session_id: str, tags: ConditionTags) -> None:
        """セッションのコンディションタグを更新し、紐づくイベントのタグJSONも同期する。"""
        tags_str = json.dumps(tags.to_dict(), ensure_ascii=False)
        with self.connect() as conn:
            conn.execute(
                "UPDATE sessions SET tags_json = ? WHERE session_id = ?",
                (tags_str, session_id),
            )
            conn.execute(
                "UPDATE events SET tags_json = ? WHERE session_id = ?",
                (tags_str, session_id),
            )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM runs r WHERE r.session_id = s.session_id) AS run_count,
                       (SELECT COUNT(*) FROM events e WHERE e.session_id = s.session_id) AS event_count
                FROM sessions s
                ORDER BY s.started_at_ms DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json"))
            result.append(item)
        return result

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["tags"] = json.loads(item.pop("tags_json"))
        return item

    # ------------------------------------------------------------------
    # ラン操作（KovaaK's 1プレイ等）
    # ------------------------------------------------------------------
    def upsert_run(self, run: RunRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, source, scenario, started_at_ms, duration_sec,
                    score, accuracy, avg_ttk_ms, kills, score_percentile, csv_path, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    score = excluded.score,
                    accuracy = excluded.accuracy,
                    avg_ttk_ms = excluded.avg_ttk_ms,
                    kills = excluded.kills,
                    score_percentile = excluded.score_percentile,
                    extra_json = excluded.extra_json
                """,
                (
                    run.run_id,
                    run.session_id,
                    run.source,
                    run.scenario,
                    run.started_at_ms,
                    run.duration_sec,
                    run.score,
                    run.accuracy,
                    run.avg_ttk_ms,
                    run.kills,
                    run.score_percentile,
                    run.csv_path,
                    json.dumps(run.extra, ensure_ascii=False),
                ),
            )

    def recompute_percentiles(self, scenario: Optional[str] = None) -> None:
        """同一シナリオ内でのスコアパーセンタイル（0.0〜1.0）を再計算し、runsとeventsに反映する。"""
        with self.connect() as conn:
            if scenario:
                scenarios = [scenario]
            else:
                scenarios = [
                    r["scenario"]
                    for r in conn.execute("SELECT DISTINCT scenario FROM runs").fetchall()
                ]

            for sc in scenarios:
                rows = conn.execute(
                    "SELECT run_id, score FROM runs WHERE scenario = ? ORDER BY score ASC",
                    (sc,),
                ).fetchall()
                n = len(rows)
                if n == 0:
                    continue
                for idx, row in enumerate(rows):
                    pct = round(idx / (n - 1), 4) if n > 1 else 0.5
                    conn.execute(
                        "UPDATE runs SET score_percentile = ? WHERE run_id = ?",
                        (pct, row["run_id"]),
                    )
                    conn.execute(
                        "UPDATE events SET run_score_percentile = ? WHERE run_id = ?",
                        (pct, row["run_id"]),
                    )

    def list_runs(
        self,
        scenario: Optional[str] = None,
        source: Optional[str] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM runs WHERE 1=1"
        params: list[Any] = []
        if scenario:
            query += " AND scenario = ?"
            params.append(scenario)
        if source:
            query += " AND source = ?"
            params.append(source)
        if start_ms is not None:
            query += " AND started_at_ms >= ?"
            params.append(int(start_ms))
        if end_ms is not None:
            query += " AND started_at_ms <= ?"
            params.append(int(end_ms))
        query += " ORDER BY started_at_ms DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        res = []
        for r in rows:
            item = dict(r)
            item["extra"] = json.loads(item.pop("extra_json"))
            res.append(item)
        return res

    def list_imported_run_keys(self) -> tuple[set[str], set[str]]:
        """重複スキャン判定用に (run_id集合, 正規化csv_path集合) のみを軽量取得する。"""
        with self.connect() as conn:
            rows = conn.execute("SELECT run_id, csv_path FROM runs").fetchall()
        run_ids: set[str] = set()
        csv_paths: set[str] = set()
        for r in rows:
            run_ids.add(str(r["run_id"]))
            if r["csv_path"]:
                csv_paths.add(str(Path(r["csv_path"]).resolve()).lower())
        return run_ids, csv_paths

    def upsert_run_with_events(
        self,
        run: RunRecord,
        events: list[UnifiedAimEvent],
        session: Optional[SessionRecord] = None,
    ) -> int:
        """セッション（任意）・ラン・紐づくイベント群を単一トランザクションで原子的に登録・置換する。"""
        with self.connect() as conn:
            if session is not None:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, source, app_name, started_at_ms, ended_at_ms, tags_json, raw_log_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        ended_at_ms = COALESCE(excluded.ended_at_ms, sessions.ended_at_ms),
                        tags_json = excluded.tags_json,
                        raw_log_path = COALESCE(excluded.raw_log_path, sessions.raw_log_path)
                    """,
                    (
                        session.session_id,
                        session.source,
                        session.app_name,
                        session.started_at_ms,
                        session.ended_at_ms,
                        json.dumps(session.tags.to_dict(), ensure_ascii=False),
                        session.raw_log_path,
                    ),
                )
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, source, scenario, started_at_ms, duration_sec,
                    score, accuracy, avg_ttk_ms, kills, score_percentile, csv_path, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    score = excluded.score,
                    accuracy = excluded.accuracy,
                    avg_ttk_ms = excluded.avg_ttk_ms,
                    kills = excluded.kills,
                    score_percentile = excluded.score_percentile,
                    extra_json = excluded.extra_json
                """,
                (
                    run.run_id,
                    run.session_id,
                    run.source,
                    run.scenario,
                    run.started_at_ms,
                    run.duration_sec,
                    run.score,
                    run.accuracy,
                    run.avg_ttk_ms,
                    run.kills,
                    run.score_percentile,
                    run.csv_path,
                    json.dumps(run.extra, ensure_ascii=False),
                ),
            )
            # 再登録時に旧イベントが残らないよう既存イベントを削除してから挿入
            conn.execute("DELETE FROM events WHERE run_id = ?", (run.run_id,))
            for ev in events:
                self._insert_event_row(conn, ev, run_id=run.run_id)
        return len(events)

    # ------------------------------------------------------------------
    # イベント操作
    # ------------------------------------------------------------------
    def _insert_event_row(
        self,
        conn: sqlite3.Connection,
        ev: UnifiedAimEvent,
        run_id: Optional[str] = None,
    ) -> None:
        m = ev.input_metrics
        c = ev.context
        o = ev.outcome
        conn.execute(
            """
            INSERT OR REPLACE INTO events (
                event_id, run_id, session_id, source, timestamp_ms, elapsed_min, scenario,
                direction_deg, direction_sector, path_efficiency, peak_velocity,
                overshoot_px, undershoot_px, overshoot_ratio, undershoot_ratio,
                micro_correction_ms, reversal_count, jerk_rms,
                on_shot_drift_px, on_shot_drift_deg, confirm_time_ms,
                reversal_latency_ms, tracking_velocity_sd,
                total_distance_px, total_duration_ms,
                cm_per_360, dpi, peak_velocity_deg, jerk_rms_deg,
                overshoot_deg, undershoot_deg, total_distance_deg, on_shot_drift_dynamic,
                hit, ttk_ms, run_score, run_score_percentile,
                tags_json, context_json, trajectory_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev.event_id,
                run_id,
                ev.meta.session_id,
                ev.source,
                ev.meta.timestamp_ms,
                ev.meta.elapsed_min,
                c.scenario,
                m.direction_deg,
                m.direction_sector,
                m.path_efficiency,
                m.peak_velocity,
                m.overshoot_px,
                m.undershoot_px,
                m.overshoot_ratio,
                m.undershoot_ratio,
                m.micro_correction_ms,
                m.reversal_count,
                m.jerk_rms,
                m.on_shot_drift_px,
                m.on_shot_drift_deg,
                m.confirm_time_ms,
                m.reversal_latency_ms,
                m.tracking_velocity_sd,
                m.total_distance_px,
                m.total_duration_ms,
                m.cm_per_360,
                m.dpi,
                m.peak_velocity_deg,
                m.jerk_rms_deg,
                m.overshoot_deg,
                m.undershoot_deg,
                m.total_distance_deg,
                m.on_shot_drift_dynamic,
                None if o.hit is None else int(o.hit),
                o.ttk_ms,
                o.run_score,
                o.run_score_percentile,
                json.dumps(ev.meta.tags.to_dict(), ensure_ascii=False),
                json.dumps(
                    {
                        "scenario": c.scenario,
                        "is_hold_fire": c.is_hold_fire,
                        "distance_band": c.distance_band,
                        "initial_angle_deg": c.initial_angle_deg,
                        "stopped_before_shot": c.stopped_before_shot,
                        "crouched": c.crouched,
                        "video_path": c.video_path,
                        "video_timestamp_sec": c.video_timestamp_sec,
                        "hand_x": c.hand_x,
                        "hand_y": c.hand_y,
                        "hand_offset": c.hand_offset,
                        "hand_zone": c.hand_zone,
                        "in_home_position": c.in_home_position,
                        "hand_tremor": c.hand_tremor,
                        "wrist_angle_deg": c.wrist_angle_deg,
                        "wrist_ratio_pct": c.wrist_ratio_pct,
                        "aim_style": c.aim_style,
                        "event_accuracy": c.event_accuracy,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(ev.trajectory, ensure_ascii=False),
            ),
        )

    def insert_events(
        self, events: list[UnifiedAimEvent], run_id: Optional[str] = None
    ) -> int:
        """統一イベントを一括挿入する。"""
        if not events:
            return 0
        with self.connect() as conn:
            for ev in events:
                self._insert_event_row(conn, ev, run_id=run_id)
        return len(events)

    def count_events(
        self,
        scenario: Optional[str] = None,
        source: Optional[str] = None,
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
    ) -> int:
        """フィルタ条件に一致するイベント総件数を返す（切り捨て検知用）。"""
        query = "SELECT COUNT(*) FROM events WHERE 1=1"
        params: list[Any] = []
        if scenario:
            query += " AND scenario = ?"
            params.append(scenario)
        if source:
            query += " AND source = ?"
            params.append(source)
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        if run_id:
            query += " AND run_id = ?"
            params.append(run_id)
        if start_ms is not None:
            query += " AND timestamp_ms >= ?"
            params.append(int(start_ms))
        if end_ms is not None:
            query += " AND timestamp_ms <= ?"
            params.append(int(end_ms))
        with self.connect() as conn:
            row = conn.execute(query, params).fetchone()
        return int(row[0]) if row else 0

    def query_events(
        self,
        scenario: Optional[str] = None,
        source: Optional[str] = None,
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        limit: int = 5000,
    ) -> list[dict[str, Any]]:
        """フィルタ条件に一致する最新 limit 件のイベントを時系列昇順で取得する。"""
        query = "SELECT * FROM events WHERE 1=1"
        params: list[Any] = []
        if scenario:
            query += " AND scenario = ?"
            params.append(scenario)
        if source:
            query += " AND source = ?"
            params.append(source)
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        if run_id:
            query += " AND run_id = ?"
            params.append(run_id)
        if start_ms is not None:
            query += " AND timestamp_ms >= ?"
            params.append(int(start_ms))
        if end_ms is not None:
            query += " AND timestamp_ms <= ?"
            params.append(int(end_ms))
        query += " ORDER BY timestamp_ms DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        rows.reverse()
        results = []
        for row in rows:
            item = dict(row)
            item["tags"] = json.loads(item.pop("tags_json"))
            item["context"] = json.loads(item.pop("context_json"))
            item["trajectory"] = json.loads(item.pop("trajectory_json"))
            item["hit"] = None if item["hit"] is None else bool(item["hit"])
            results.append(item)
        return results

    def get_event(self, event_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["tags"] = json.loads(item.pop("tags_json"))
        item["context"] = json.loads(item.pop("context_json"))
        item["trajectory"] = json.loads(item.pop("trajectory_json"))
        item["hit"] = None if item["hit"] is None else bool(item["hit"])
        return item

    def list_scenarios(self) -> list[dict[str, Any]]:
        """登録済みシナリオ一覧（runs と events を統合して集計）を返す。"""
        with self.connect() as conn:
            rows = conn.execute(
                """
                WITH run_agg AS (
                    SELECT scenario, source,
                           COUNT(*) AS run_count,
                           AVG(score) AS avg_score,
                           MAX(score) AS best_score
                    FROM runs
                    GROUP BY scenario, source
                ),
                ev_agg AS (
                    SELECT scenario, source,
                           COUNT(*) AS event_count
                    FROM events
                    GROUP BY scenario, source
                )
                SELECT r.scenario, r.source,
                       COALESCE(e.event_count, 0) AS event_count,
                       r.run_count,
                       ROUND(r.avg_score, 2) AS avg_score,
                       ROUND(r.best_score, 2) AS best_score
                FROM run_agg r
                LEFT JOIN ev_agg e ON r.scenario = e.scenario AND r.source = e.source
                UNION
                SELECT e.scenario, e.source,
                       e.event_count,
                       0 AS run_count,
                       NULL AS avg_score,
                       NULL AS best_score
                FROM ev_agg e
                WHERE NOT EXISTS (
                    SELECT 1 FROM run_agg r WHERE r.scenario = e.scenario AND r.source = e.source
                )
                ORDER BY run_count DESC, event_count DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_all(self) -> None:
        """全データを削除する（テスト・デモ再生成用）。"""
        with self.connect() as conn:
            conn.execute("DELETE FROM events")
            conn.execute("DELETE FROM runs")
            conn.execute("DELETE FROM sessions")

    def delete_demo_data(self) -> dict[str, int]:
        """デモデータ（sess_demo_*）のみを削除し、実データは保持する。"""
        with self.connect() as conn:
            ev_del = conn.execute(
                "DELETE FROM events WHERE session_id LIKE 'sess_demo_%'"
            ).rowcount
            run_del = conn.execute(
                "DELETE FROM runs WHERE session_id LIKE 'sess_demo_%'"
            ).rowcount
            sess_del = conn.execute(
                "DELETE FROM sessions WHERE session_id LIKE 'sess_demo_%'"
            ).rowcount
        self.recompute_percentiles()
        return {
            "deleted_sessions": sess_del,
            "deleted_runs": run_del,
            "deleted_events": ev_del,
        }

    # ------------------------------------------------------------------
    # デバイス／環境変更マイルストーン操作（Phase 3）
    # ------------------------------------------------------------------
    def upsert_milestone(
        self,
        milestone_id: str,
        date_ms: int,
        category: str,
        label: str,
        note: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO milestones (milestone_id, date_ms, category, label, note)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(milestone_id) DO UPDATE SET
                    date_ms = excluded.date_ms,
                    category = excluded.category,
                    label = excluded.label,
                    note = excluded.note
                """,
                (milestone_id, int(date_ms), category, label, note),
            )

    def list_milestones(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM milestones ORDER BY date_ms DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_milestone(self, milestone_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM milestones WHERE milestone_id = ?", (milestone_id,)
            )
        return cur.rowcount > 0
