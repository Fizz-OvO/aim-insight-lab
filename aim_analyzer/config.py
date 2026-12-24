"""全体設定・定数定義モジュール"""

from pathlib import Path

# プロジェクトルートとデータ保存ディレクトリ
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_LOG_DIR = DATA_DIR / "raw_logs"
DB_PATH = DATA_DIR / "aim_analyzer.db"

# 監視対象プロセス設定（アプリ名 -> 実行ファイル名リスト）
WATCH_TARGETS: dict[str, list[str]] = {
    "kovaaks": [
        "FPSAimTrainer-Win64-Shipping.exe",
        "FPSAimTrainer.exe",
    ],
    "valorant": [
        "VALORANT-Win64-Shipping.exe",
    ],
}

# デフォルトのKovaaK's Statsフォルダ候補（環境に応じてUIから指定可能）
DEFAULT_KOVAAKS_STATS_DIRS: list[Path] = [
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\FPSAimTrainer\FPSAimTrainer\stats"),
    Path(r"D:\SteamLibrary\steamapps\common\FPSAimTrainer\FPSAimTrainer\stats"),
    Path(r"E:\SteamLibrary\steamapps\common\FPSAimTrainer\FPSAimTrainer\stats"),
]

# 動作セグメンテーション＆指標計算のデフォルトパラメータ
ANALYSIS_PARAMS = {
    # 射撃前後ブレ算出ウィンドウ（ms）
    "on_shot_window_ms": 25.0,
    # 1イベントの最大さかのぼり時間（ms）
    "max_event_lookback_ms": 1500.0,
    # 1イベントの最小移動距離（px未満は誤クリック等として除外）
    "min_event_distance_px": 15.0,
    # 静止判定の速度閾値（px/sec）
    "idle_velocity_px_per_sec": 60.0,
    # 初動フェーズ終了判定：ピーク速度に対する比率
    "ballistic_end_velocity_ratio": 0.25,
    # 切り返し安定判定の速度閾値（px/sec）
    "reversal_stable_velocity_px_per_sec": 180.0,
    # 崩れ検知の時間バケット幅（分）
    "fatigue_bucket_minutes": 10.0,
    # 好調/不調群の上下パーセンタイル
    "top_bottom_percentile": 0.20,
    # 平滑化フィルタ設定（savgol: 窓幅9ms・次数3 / butter: カットオフ35Hz 2次ゼロ位相）
    "smoothing_method": "savgol",
    "savgol_window_ms": 9,
    "savgol_polyorder": 3,
    "butter_cutoff_hz": 35.0,
    # ラン境界クリッピング（開始後・終了前のメニュー操作ノイズ除外 ms）
    "run_clip_start_ms": 500,
    "run_clip_end_ms": 500,
    # 方向別バイアスの最小サンプル閾値
    "dir_min_samples": 5,
}

# 記録対象の主要仮想キーコード（Windows VK_*）
TRACKED_VIRTUAL_KEYS: dict[int, str] = {
    0x57: "W",
    0x41: "A",
    0x53: "S",
    0x44: "D",
    0x11: "CTRL",
    0xA2: "LCTRL",
    0x10: "SHIFT",
    0xA0: "LSHIFT",
    0x20: "SPACE",
    0x43: "C",
    0x52: "R",
}


def ensure_data_dirs() -> None:
    """データ保存用ディレクトリを自動作成する。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_LOG_DIR.mkdir(parents=True, exist_ok=True)
