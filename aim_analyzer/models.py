"""統一イベントスキーマおよびデータモデル定義（Phase 1〜3 共通）"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ConditionTags:
    """10秒コンディション入力タグ（セッション単位）"""

    eye_fatigue: int = 3  # 1(元気)〜5(強い眼精疲労)
    hand_feel: str = "normal"  # "light" / "normal" / "heavy"
    warmup: bool = False  # ウォームアップ済みか
    focus_tag: str = "normal"  # "flow" / "relaxed" / "normal" / "tense" / "distracted"
    sleep_hours: Optional[float] = None  # 任意：睡眠時間
    note: str = ""  # 任意メモ

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ConditionTags":
        if not data:
            return cls()
        return cls(
            eye_fatigue=int(data.get("eye_fatigue", 3)),
            hand_feel=str(data.get("hand_feel", "normal")),
            warmup=bool(data.get("warmup", False)),
            focus_tag=str(data.get("focus_tag", "normal")),
            sleep_hours=data.get("sleep_hours"),
            note=str(data.get("note", "")),
        )


@dataclass
class EventMeta:
    """イベントのセッション・時刻・コンディション情報"""

    session_id: str
    timestamp_ms: int
    elapsed_min: float
    tags: ConditionTags = field(default_factory=ConditionTags)


@dataclass
class InputMetrics:
    """9つのコア指標を含む操作の質メトリクス"""

    # 1. 直線率（0.0〜1.0）
    path_efficiency: float = 0.0
    # 2. 方向・8方向セクター
    direction_deg: float = 0.0
    direction_sector: str = "E"
    # 初動ピーク速度（px/sec）
    peak_velocity: float = 0.0
    # 3. オーバー／アンダーシュート量と率
    overshoot_px: float = 0.0
    undershoot_px: float = 0.0
    overshoot_ratio: float = 0.0
    undershoot_ratio: float = 0.0
    # 4. 微調整時間 ＆ 往復回数
    micro_correction_ms: float = 0.0
    reversal_count: int = 0
    # 5. 躍度（Jerk RMS）
    jerk_rms: float = 0.0
    # 6. 射撃時ブレ（前後 ±25ms）
    on_shot_drift_px: float = 0.0
    on_shot_drift_deg: float = 0.0
    # 7. 確認猶予（減速収束〜射撃入力）
    confirm_time_ms: float = 0.0
    # 8. 切り返し遅延（方向反転〜再加速安定）
    reversal_latency_ms: Optional[float] = None
    # 9. 速度の安定度（トラッキング区間速度SD）
    tracking_velocity_sd: Optional[float] = None
    # 補助：総移動距離・到達時間
    total_distance_px: float = 0.0
    total_duration_ms: float = 0.0
    # Phase 1: 物理単位（deg）正規化・動的シナリオ向け射撃時ブレ
    cm_per_360: Optional[float] = None
    dpi: Optional[int] = None
    peak_velocity_deg: Optional[float] = None
    jerk_rms_deg: Optional[float] = None
    overshoot_deg: Optional[float] = None
    undershoot_deg: Optional[float] = None
    total_distance_deg: Optional[float] = None
    on_shot_drift_dynamic: Optional[float] = None


@dataclass
class EventContext:
    """状況コンテキスト（練習・実戦共通）"""

    scenario: str
    is_hold_fire: Optional[bool] = None  # 射撃キー押しっぱなし（トラッキング/スイッチ系）か
    # Phase 3 実戦用フィールド（練習時は None）
    distance_band: Optional[str] = None  # "close" / "mid" / "long"
    initial_angle_deg: Optional[float] = None
    stopped_before_shot: Optional[bool] = None
    crouched: Optional[bool] = None
    video_path: Optional[str] = None
    video_timestamp_sec: Optional[float] = None
    # 手元カメラ追跡フィールド（任意）
    hand_x: Optional[float] = None
    hand_y: Optional[float] = None
    hand_offset: Optional[float] = None
    hand_zone: Optional[str] = None  # "home" | "left" | "right" | "forward" | "back"
    in_home_position: Optional[bool] = None
    hand_tremor: Optional[float] = None
    wrist_angle_deg: Optional[float] = None
    wrist_ratio_pct: Optional[float] = None  # 手首寄与率 (0..100%、残り=腕寄与率)
    aim_style: Optional[str] = None  # "wrist" | "hybrid" | "arm"
    event_accuracy: Optional[float] = None  # 1イベント単位の実命中率 (0.0..1.0)  # 橈屈(+) / 尺屈(-) 相対角度
    wrist_rom_pct: Optional[float] = None    # 個人可動域に対する割合(%)
    wrist_angle_deg: Optional[float] = None


@dataclass
class EventOutcome:
    """結果指標（命中・TTK・スコアパーセンタイル）"""

    hit: Optional[bool] = None
    ttk_ms: Optional[float] = None
    run_score: Optional[float] = None
    run_score_percentile: Optional[float] = None


@dataclass
class UnifiedAimEvent:
    """練習・実戦共通の統一エイムイベントスキーマ"""

    event_id: str
    source: str  # "aim_trainer" | "valorant_match" | "manual_raw"
    meta: EventMeta
    input_metrics: InputMetrics
    context: EventContext
    outcome: EventOutcome
    # 可視化用の間引き軌跡ポイント [{"t": ms, "x": px, "y": px, "v": px/s, "phase": "ballistic"|"micro"|"confirm"}]
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    def to_schema_dict(self) -> dict[str, Any]:
        """仕様準拠のネスト構造JSON辞書を返す。"""
        return {
            "event_id": self.event_id,
            "source": self.source,
            "meta": {
                "session_id": self.meta.session_id,
                "timestamp_ms": self.meta.timestamp_ms,
                "elapsed_min": round(self.meta.elapsed_min, 2),
                "tags": self.meta.tags.to_dict(),
            },
            "input_metrics": asdict(self.input_metrics),
            "context": asdict(self.context),
            "outcome": asdict(self.outcome),
        }


@dataclass
class SessionRecord:
    """セッション管理レコード"""

    session_id: str
    source: str  # "aim_trainer" | "valorant_match"
    app_name: str  # "kovaaks" | "valorant" | "manual"
    started_at_ms: int
    ended_at_ms: Optional[int] = None
    tags: ConditionTags = field(default_factory=ConditionTags)
    raw_log_path: Optional[str] = None


@dataclass
class RunRecord:
    """1ラン（KovaaK's 1挑戦 / 実戦1ラウンド等）の集計レコード"""

    run_id: str
    session_id: str
    source: str
    scenario: str
    started_at_ms: int
    duration_sec: float
    score: float
    accuracy: Optional[float] = None
    avg_ttk_ms: Optional[float] = None
    kills: Optional[int] = None
    score_percentile: Optional[float] = None
    csv_path: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)
