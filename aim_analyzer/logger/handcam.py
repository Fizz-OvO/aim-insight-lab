"""手元カメラ（Webカメラ / 仮想カメラ）軽量リアルタイムトラッカー＆ロガー"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from aim_analyzer.config import DATA_DIR, ensure_data_dirs

HANDCAM_LOG_DIR = DATA_DIR / "handcam_logs"
HANDCAM_REF_IMAGE = DATA_DIR / "handcam_ref.jpg"


class _OneEuroFilter:
    """静止時はジッターを強く抑制し、高速フリック時は遅延を最小化する軽量 One Euro Filter。"""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self, x: float) -> None:
        self._x_prev = x
        self._dx_prev = 0.0
        self._t_prev = time.perf_counter()

    def filter(self, x: float, now: Optional[float] = None) -> float:
        t = now if now is not None else time.perf_counter()
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x
        dt = max(1e-3, t - self._t_prev)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


def infer_orientation_from_arm_vector(
    arm_x: float,
    arm_y: float,
    hand_x: float,
    hand_y: float,
) -> int:
    """
    前腕 -> 手＋マウスの向きから、カメラの回転角 (0 / 90 / 180 / 270 度) を自動判別する。
    プレイヤー視点では常に「前腕(手前) -> 手(奥・上)」が上方向 (dy < 0) になる。
    """
    dx = hand_x - arm_x
    dy = hand_y - arm_y
    if abs(dy) >= abs(dx):
        return 0 if dy < 0 else 180
    return 270 if dx > 0 else 90


def rotate_point_to_player_view(
    px: float,
    py: float,
    orientation_deg: int = 0,
) -> tuple[float, float]:
    """パッド内正規化座標 (px, py) をカメラ回転角に応じてプレイヤー視点（上が奥）へ回転する。"""
    rot = int(orientation_deg) % 360
    if rot == 180:
        return 1.0 - px, 1.0 - py
    if rot == 90:
        return py, 1.0 - px
    if rot == 270:
        return 1.0 - py, px
    return px, py


def classify_hand_zone(
    x: float,
    y: float,
    home_x: float,
    home_y: float,
    home_radius: float,
    orientation_deg: int = 0,
) -> tuple[str, float, bool]:
    """
    正規化座標 (x, y) とホームポジション (home_x, home_y, home_radius) から、
    プレイヤー視点（カメラ回転補正済み）のゾーン ('home' / 'left' / 'right' / 'forward' / 'back')、
    ホーム半径比オフセット (offset_norm)、ホーム内判定 (in_home) を返す。
    """
    vx, vy = rotate_point_to_player_view(x, y, orientation_deg)
    vhx, vhy = rotate_point_to_player_view(home_x, home_y, orientation_deg)
    dx = vx - vhx
    dy = vy - vhy
    dist = math.hypot(dx, dy)
    r = max(0.02, float(home_radius))
    offset_norm = dist / r
    if offset_norm <= 1.0:
        return "home", round(offset_norm, 3), True

    # プレイヤー視点（上=奥 forward, 下=手前 back, 左=left, 右=right）
    if abs(dx) >= abs(dy):
        zone = "right" if dx > 0 else "left"
    else:
        zone = "forward" if dy < 0 else "back"
    return zone, round(offset_norm, 3), False


def list_available_cameras(max_index: int = 5) -> list[dict[str, Any]]:
    """利用可能な Webカメラ / 仮想カメラのデバイス番号一覧を返す。"""
    try:
        import cv2  # type: ignore
    except ImportError:
        return []

    found: list[dict[str, Any]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            found.append({"index": idx, "label": f"Camera {idx} ({w}x{h})"})
        cap.release()
    return found


class HandCamTracker:
    """
    低負荷（320x240 / 約20fps）で手元カメラからマウス・手の位置と微細振動（テンション）を
    リアルタイム追跡し、JSONL へ記録するコントローラ。
    どんな画角でもプレビュー上のワンクリックでホームポジションと追跡テンプレートを登録できる。
    """

    def __init__(self) -> None:
        ensure_data_dirs()
        HANDCAM_LOG_DIR.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._device_index: int = 0
        self._error: Optional[str] = None

        # キャリブレーション設定（正規化座標 0.0〜1.0）
        self._home_x: float = 0.5
        self._home_y: float = 0.55
        self._home_radius: float = 0.14
        self._calibrated: bool = False
        # パッド探索エリア [x1, y1, x2, y2] と モニター等の除外マスク [[x1, y1, x2, y2], ...]
        self._pad_roi: Optional[list[float]] = None
        self._exclude_masks: list[list[float]] = []
        self._pad_lab_ref: Optional[np.ndarray] = None
        # ピクセル単位の動的背景 Lab マップ (H, W, 3) float32
        self._bg_lab: Optional[np.ndarray] = None

        # One Euro Filter (X, Y)
        self._filter_x = _OneEuroFilter(min_cutoff=1.4, beta=0.12)
        self._filter_y = _OneEuroFilter(min_cutoff=1.4, beta=0.12)

        # 手首角度（尺屈・橈屈）＆ カメラ向き自動判別状態
        self._wrist_zero_deg: Optional[float] = None
        self._cur_wrist_deg: Optional[float] = None
        self._cur_wrist_pt: Optional[tuple[float, float]] = None
        self._cur_arm_pt: Optional[tuple[float, float]] = None
        self._orientation_deg: int = 0
        self._orientation_auto: bool = True

        # Raw Input センサーフュージョン（未検出時の予測補完用）
        self._raw_dx_accum: float = 0.0
        self._raw_dy_accum: float = 0.0
        self._fusion_pairs: list[tuple[float, float, float, float]] = []
        self._affine_mat: Optional[np.ndarray] = None  # 2x2: [dx_raw, dy_raw] -> [dx_cam_norm, dy_cam_norm]
        self._is_predicted: bool = False
        self._pred_streak: int = 0
        self._liftoff_count: int = 0

        # 保存済みの手元カメラ設定（ROI・除外マスク・ホーム・半径）を復元
        self._load_saved_config()

        # 追跡状態（OpenCV グレースケールテンプレート＆前フレーム）
        self._template_gray: Optional[np.ndarray] = None
        self._prev_roi_gray: Optional[np.ndarray] = None
        self._cur_x: float = self._home_x
        self._cur_y: float = self._home_y
        self._cur_zone: str = "home"
        self._cur_offset: float = 0.0
        self._cur_tremor: float = 0.0
        self._cur_conf: float = 0.0

        # プレビュー用最新フレーム
        self._latest_frame_bgr: Optional[np.ndarray] = None

        # ログ記録状態
        self._recording: bool = False
        self._log_path: Optional[Path] = None
        self._buffer: list[str] = []
        self._sample_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self, device_index: int = 0) -> None:
        """指定デバイス番号のWebカメラキャプチャをバックグラウンド開始する。"""
        if self._running and self._device_index == device_index:
            return
        if self._running:
            self.stop()

        self._device_index = int(device_index)
        self._error = None
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop, name="HandCamLoop", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """カメラキャプチャとログ記録を安全に停止する。"""
        self.stop_recording()
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def start_recording(self, session_id: str) -> Optional[Path]:
        """手元カメラの追跡ログを JSONL へ記録開始する。"""
        if not self._running:
            return None
        HANDCAM_LOG_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._log_path = HANDCAM_LOG_DIR / f"{session_id}.jsonl"
            self._buffer = []
            self._sample_count = 0
            self._recording = True
            return self._log_path

    def stop_recording(self) -> Optional[Path]:
        """記録バッファを書き出して記録を停止する。"""
        with self._lock:
            if not self._recording:
                return self._log_path
            self._recording = False
            lines = self._buffer
            self._buffer = []
            path = self._log_path
        if path and lines:
            with path.open("a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        return path

    def _load_saved_config(self) -> None:
        from aim_analyzer.settings import load_settings

        cfg = load_settings().get("handcam_config") or {}
        if "home_x" in cfg and "home_y" in cfg:
            self._home_x = float(cfg["home_x"])
            self._home_y = float(cfg["home_y"])
            self._calibrated = bool(cfg.get("calibrated", True))
        if "home_radius" in cfg:
            self._home_radius = float(cfg["home_radius"])
        if cfg.get("pad_roi") and len(cfg["pad_roi"]) == 4:
            self._pad_roi = [float(v) for v in cfg["pad_roi"]]
        if isinstance(cfg.get("exclude_masks"), list):
            self._exclude_masks = [
                [float(v) for v in m] for m in cfg["exclude_masks"] if isinstance(m, list) and len(m) == 4
            ]
        if "orientation_deg" in cfg:
            self._orientation_deg = int(cfg["orientation_deg"]) % 360
        if "orientation_auto" in cfg:
            self._orientation_auto = bool(cfg["orientation_auto"])

    def _save_config(self) -> None:
        from aim_analyzer.settings import save_settings

        with self._lock:
            hc_cfg = {
                "calibrated": self._calibrated,
                "home_x": round(self._home_x, 4),
                "home_y": round(self._home_y, 4),
                "home_radius": round(self._home_radius, 4),
                "pad_roi": [round(v, 4) for v in self._pad_roi] if self._pad_roi else None,
                "exclude_masks": [[round(v, 4) for v in m] for m in self._exclude_masks],
                "orientation_deg": self._orientation_deg,
                "orientation_auto": self._orientation_auto,
            }
        save_settings({"handcam_config": hc_cfg})

    def set_orientation(self, mode: str) -> dict[str, Any]:
        """カメラ向きを設定（'auto' または '0'/'90'/'180'/'270'）。"""
        with self._lock:
            if mode == "auto":
                self._orientation_auto = True
            else:
                self._orientation_auto = False
                self._orientation_deg = int(mode) % 360
        self._save_config()
        return self.get_status()

    def set_pad_roi(self, rect: Optional[list[float]]) -> dict[str, Any]:
        """マウスパッドの探索エリア [x1, y1, x2, y2] を設定・保存する。"""
        with self._lock:
            if rect and len(rect) == 4:
                x1, x2 = sorted([max(0.0, min(1.0, float(rect[0]))), max(0.0, min(1.0, float(rect[2])))])
                y1, y2 = sorted([max(0.0, min(1.0, float(rect[1]))), max(0.0, min(1.0, float(rect[3])))])
                if (x2 - x1) >= 0.08 and (y2 - y1) >= 0.08:
                    self._pad_roi = [x1, y1, x2, y2]
                    self._pad_lab_ref = None  # 次フレームでパッド背景色を自動再学習
            else:
                self._pad_roi = None
                self._pad_lab_ref = None
        self._save_config()
        return self.get_status()

    def add_exclude_mask(self, rect: list[float]) -> dict[str, Any]:
        """モニターの角などの除外マスク [x1, y1, x2, y2] を追加・保存する。"""
        if len(rect) == 4:
            x1, x2 = sorted([max(0.0, min(1.0, float(rect[0]))), max(0.0, min(1.0, float(rect[2])))])
            y1, y2 = sorted([max(0.0, min(1.0, float(rect[1]))), max(0.0, min(1.0, float(rect[3])))])
            if (x2 - x1) >= 0.02 and (y2 - y1) >= 0.02:
                with self._lock:
                    self._exclude_masks.append([x1, y1, x2, y2])
                    self._pad_lab_ref = None
                self._save_config()
        return self.get_status()

    def clear_masks(self) -> dict[str, Any]:
        """除外マスクとパッドROIをクリアする。"""
        with self._lock:
            self._exclude_masks = []
            self._pad_roi = None
            self._pad_lab_ref = None
        self._save_config()
        return self.get_status()

    def calibrate_home(
        self,
        norm_x: float,
        norm_y: float,
        home_radius: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        プレビュー上のクリック位置 (0..1, 0..1) をホームポジションとして登録し、
        その周囲のマウス／手元テンプレートおよびパッド背景色（Lab）を学習する。
        """
        import cv2  # type: ignore

        nx = max(0.05, min(0.95, float(norm_x)))
        ny = max(0.05, min(0.95, float(norm_y)))

        with self._lock:
            self._home_x = nx
            self._home_y = ny
            if home_radius is not None:
                self._home_radius = max(0.03, min(0.35, float(home_radius)))
            self._cur_x = nx
            self._cur_y = ny
            self._calibrated = True
            frame = self._latest_frame_bgr.copy() if self._latest_frame_bgr is not None else None
            pad_roi = list(self._pad_roi) if self._pad_roi else None
            ex_masks = [list(m) for m in self._exclude_masks]

        if frame is not None:
            cv2.imwrite(str(HANDCAM_REF_IMAGE), frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            h, w = gray.shape[:2]
            cx, cy = int(nx * w), int(ny * h)
            half = max(16, min(26, min(w, h) // 10))
            x0, x1 = max(0, cx - half), min(w, cx + half)
            y0, y1 = max(0, cy - half), min(h, cy + half)
            tmpl = gray[y0:y1, x0:x1].copy()

            # パッド背景色（Lab）をROI内（マウス周辺と除外マスクを除く）の中央値から自動学習
            valid_mask = self._build_valid_mask(h, w, pad_roi, ex_masks)
            cv2.circle(valid_mask, (cx, cy), max(half * 2, 34), 0, -1)
            pad_pixels = lab[valid_mask > 0]
            pad_lab_ref = np.median(pad_pixels, axis=0).astype(np.float32) if len(pad_pixels) > 30 else None
            bg_lab = (
                np.broadcast_to(pad_lab_ref, (h, w, 3)).astype(np.float32).copy()
                if pad_lab_ref is not None
                else None
            )

            with self._lock:
                self._template_gray = tmpl
                self._prev_roi_gray = tmpl.copy()
                self._pad_lab_ref = pad_lab_ref
                self._bg_lab = bg_lab
                self._filter_x.reset(nx)
                self._filter_y.reset(ny)
                # 次の有効フレームの手首角度を 0°（ホーム基準）として再初期化
                self._wrist_zero_deg = None
                self._cur_wrist_deg = 0.0

        self._save_config()
        return self.get_status()

    def update_radius(self, home_radius: float) -> dict[str, Any]:
        with self._lock:
            self._home_radius = max(0.03, min(0.35, float(home_radius)))
        self._save_config()
        return self.get_status()

    def feed_raw_delta(self, dx: float, dy: float) -> None:
        """Windows Raw Input の相対移動量 (dx, dy) をリアルタイム蓄積する。"""
        with self._lock:
            self._raw_dx_accum += float(dx)
            self._raw_dy_accum += float(dy)

    def _fit_affine_from_pairs(self) -> None:
        """蓄積した (raw_dx, raw_dy) -> (cam_dx, cam_dy) ペアから最小二乗法で 2x2 変換行列を学習する。"""
        if len(self._fusion_pairs) < 8:
            return
        arr = np.array(self._fusion_pairs[-40:], dtype=np.float64)
        X = arr[:, :2]  # (N, 2): raw_dx, raw_dy
        Y = arr[:, 2:]  # (N, 2): cam_dx, cam_dy
        # 正則化付き最小二乗（特異行列防止）
        reg = 1e-4 * np.eye(2)
        try:
            M = np.linalg.solve(X.T @ X + reg, X.T @ Y)  # (2, 2)
            # 異常値ガード（1カウントで画面半分飛ぶような破綻を防ぐ）
            if np.all(np.isfinite(M)) and float(np.max(np.abs(M))) < 0.05:
                self._affine_mat = M
        except np.linalg.LinAlgError:
            pass

    @staticmethod
    def _build_valid_mask(
        h: int,
        w: int,
        pad_roi: Optional[list[float]],
        exclude_masks: list[list[float]],
    ) -> np.ndarray:
        """有効な追跡領域（パッドROI内 かつ 除外マスク外）を 255 とするバイナリマスクを作る。"""
        mask = np.zeros((h, w), dtype=np.uint8)
        if pad_roi and len(pad_roi) == 4:
            rx0, rx1 = int(pad_roi[0] * w), int(pad_roi[2] * w)
            ry0, ry1 = int(pad_roi[1] * h), int(pad_roi[3] * h)
            mask[max(0, ry0) : min(h, ry1), max(0, rx0) : min(w, rx1)] = 255
        else:
            mask[:, :] = 255

        for m in exclude_masks:
            mx0, mx1 = int(m[0] * w), int(m[2] * w)
            my0, my1 = int(m[1] * h), int(m[3] * h)
            mask[max(0, my0) : min(h, my1), max(0, mx0) : min(w, mx1)] = 0
        return mask

    def _track_frame(self, frame_bgr: np.ndarray) -> None:
        """
        動的ピクセル背景 Lab マップ ＋ ヒステリシス二値化 ＋ 黒アームカバー/手・マウス3色分離 ＋
        手首角度（尺屈・橈屈）推定 ＋ One Euro Filter による軽量・高精度追跡。
        """
        import cv2  # type: ignore

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        lab_f = lab.astype(np.float32)
        h, w = gray.shape[:2]

        with self._lock:
            tmpl = self._template_gray
            prev_x, prev_y = self._cur_x, self._cur_y
            home_x, home_y, home_r = self._home_x, self._home_y, self._home_radius
            prev_roi = self._prev_roi_gray
            pad_roi = list(self._pad_roi) if self._pad_roi else None
            ex_masks = [list(m) for m in self._exclude_masks]
            pad_lab_ref = self._pad_lab_ref
            bg_lab = self._bg_lab
            calibrated = self._calibrated
            wrist_zero = self._wrist_zero_deg

        if not calibrated and pad_roi is None:
            return

        valid_mask = self._build_valid_mask(h, w, pad_roi, ex_masks)

        # 背景マップ未初期化なら ROI 内の中央値で初期化
        if bg_lab is None or bg_lab.shape[:2] != (h, w):
            if pad_lab_ref is None:
                valid_px = lab[valid_mask > 0]
                if len(valid_px) > 50:
                    pad_lab_ref = np.median(valid_px, axis=0).astype(np.float32)
            if pad_lab_ref is not None:
                bg_lab = np.broadcast_to(pad_lab_ref, (h, w, 3)).astype(np.float32).copy()
                with self._lock:
                    self._pad_lab_ref = pad_lab_ref
                    self._bg_lab = bg_lab

        cx_px, cy_px = int(prev_x * w), int(prev_y * h)
        best_val = 0.0
        found_by_fg = False
        wrist_deg_rel: Optional[float] = None
        wrist_pt_norm: Optional[tuple[float, float]] = None
        arm_pt_norm: Optional[tuple[float, float]] = None
        fg_union: Optional[np.ndarray] = None

        # 1) 動的ピクセル背景 Lab 差分 ＋ ヒステリシス二値化（影内のマウス先端ちぎれを救済）
        if bg_lab is not None:
            dl = lab_f[:, :, 0] - bg_lab[:, :, 0]
            da = lab_f[:, :, 1] - bg_lab[:, :, 1]
            db = lab_f[:, :, 2] - bg_lab[:, :, 2]
            # 影の誤検出を抑えつつ黒アームカバー・肌・白マウスを検出
            w_dl = np.where(dl < 0, dl * 0.35, dl * 0.75)
            color_dist = np.sqrt(w_dl**2 + (da * 1.5) ** 2 + (db * 1.5) ** 2)

            strong = ((color_dist > 17.5) & (valid_mask > 0)).astype(np.uint8)
            weak = ((color_dist > 10.5) & (valid_mask > 0)).astype(np.uint8)

            # ヒステリシス連結救済：weak 成分のうち strong と重なるものだけを残す
            n_w, w_labels = cv2.connectedComponents(weak, connectivity=8)
            if n_w > 1:
                strong_ids = np.unique(w_labels[strong > 0])
                strong_ids = strong_ids[strong_ids != 0]
                fg = np.isin(w_labels, strong_ids).astype(np.uint8) * 255
            else:
                fg = strong * 255

            kernel = np.ones((5, 5), np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
            fg_union = fg

            # 2) 前景の3色分離：黒アームカバー vs 手＋白マウス
            #    OpenCV Lab: L=0..255, a/b=0..255(中心128)
            chroma = np.hypot(lab_f[:, :, 1] - 128.0, lab_f[:, :, 2] - 128.0)
            arm_mask = ((fg > 0) & (lab_f[:, :, 0] < 92.0) & (chroma < 20.0)).astype(np.uint8) * 255
            hand_mask = ((fg > 0) & (arm_mask == 0)).astype(np.uint8) * 255

            # 手＋白マウス領域から最大連結成分を抽出して追跡点とする
            n_h, h_labels, h_stats, h_centroids = cv2.connectedComponentsWithStats(hand_mask, connectivity=8)
            best_h_score = -1.0
            best_h = None
            for lbl in range(1, n_h):
                area = int(h_stats[lbl, cv2.CC_STAT_AREA])
                if area < 90 or area > (h * w * 0.5):
                    continue
                hx_c, hy_c = float(h_centroids[lbl][0]), float(h_centroids[lbl][1])
                dist_prev = math.hypot(hx_c - prev_x * w, hy_c - prev_y * h)
                sc = area / (1.0 + dist_prev * 0.025)
                if sc > best_h_score:
                    best_h_score = sc
                    best_h = (hx_c, hy_c, area, lbl)

            if best_h is not None:
                cx_px, cy_px = int(best_h[0]), int(best_h[1])
                best_val = min(0.99, 0.70 + min(0.29, best_h[2] / 4000.0))
                found_by_fg = True

                # 3) 手首角度（尺屈・橈屈）推定：黒アームカバーと手＋マウスの2セグメント法
                hand_main = (h_labels == best_h[3]).astype(np.uint8) * 255
                arm_area = int(np.count_nonzero(arm_mask))
                if arm_area >= 60:
                    arm_dil = cv2.dilate(arm_mask, np.ones((7, 7), np.uint8), iterations=1)
                    joint_band = (arm_dil > 0) & (hand_main > 0)
                    jy, jx = np.where(joint_band)
                    ay, ax = np.where(arm_mask > 0)
                    if len(jx) >= 6 and len(ax) >= 30:
                        wx_px, wy_px = float(np.mean(jx)), float(np.mean(jy))
                        ax_px, ay_px = float(np.mean(ax)), float(np.mean(ay))
                        # 前腕ベクトル (arm -> wrist) と 手・マウスベクトル (wrist -> hand)
                        v_arm_x, v_arm_y = wx_px - ax_px, wy_px - ay_px
                        v_hand_x, v_hand_y = best_h[0] - wx_px, best_h[1] - wy_px
                        if math.hypot(v_arm_x, v_arm_y) > 8.0 and math.hypot(v_hand_x, v_hand_y) > 6.0:
                            cross = v_arm_x * v_hand_y - v_arm_y * v_hand_x
                            dot = v_arm_x * v_hand_x + v_arm_y * v_hand_y
                            raw_deg = math.degrees(math.atan2(cross, dot))
                            if wrist_zero is None:
                                wrist_zero = raw_deg
                                with self._lock:
                                    self._wrist_zero_deg = raw_deg
                            rel = ((raw_deg - wrist_zero + 180.0) % 360.0) - 180.0
                            wrist_deg_rel = round(rel, 1)
                            wrist_pt_norm = (wx_px / w, wy_px / h)
                            arm_pt_norm = (ax_px / w, ay_px / h)
                            # 前腕 -> 手の向きからカメラ回転角を自動判別（自動モード時）
                            if self._orientation_auto:
                                detected_rot = infer_orientation_from_arm_vector(
                                    ax_px, ay_px, best_h[0], best_h[1]
                                )
                                if detected_rot != self._orientation_deg:
                                    with self._lock:
                                        self._orientation_deg = detected_rot
                                    self._save_config()

            # 4) 動的背景マップの緩やかな更新（前景から十分離れた画素のみ alpha=0.01 で学習）
            fg_safe = cv2.dilate(fg, np.ones((15, 15), np.uint8), iterations=1)
            bg_upd_mask = (valid_mask > 0) & (fg_safe == 0)
            if np.any(bg_upd_mask):
                bg_lab[bg_upd_mask] = bg_lab[bg_upd_mask] * 0.99 + lab_f[bg_upd_mask] * 0.01
                with self._lock:
                    self._bg_lab = bg_lab

        # 5) 前景抽出できない場合のフォールバック：有効マスク内でテンプレート探索
        if (not found_by_fg) and tmpl is not None and tmpl.size > 0:
            th, tw = tmpl.shape[:2]
            if h > th and w > tw:
                masked_gray = gray.copy()
                masked_gray[valid_mask == 0] = int(np.median(gray[valid_mask > 0])) if np.any(valid_mask > 0) else 128
                res = cv2.matchTemplate(masked_gray, tmpl, cv2.TM_CCOEFF_NORMED)
                vh, vw = res.shape[:2]
                center_valid = valid_mask[th // 2 : th // 2 + vh, tw // 2 : tw // 2 + vw]
                res[center_valid == 0] = -1.0
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if float(max_val) > 0.35:
                    best_val = float(max_val)
                    cx_px = max_loc[0] + tw // 2
                    cy_px = max_loc[1] + th // 2

        # Raw Input の直近フレーム間移動量を取得して予測位置を計算
        with self._lock:
            rdx = self._raw_dx_accum
            rdy = self._raw_dy_accum
            self._raw_dx_accum = 0.0
            self._raw_dy_accum = 0.0
            affine_m = self._affine_mat.copy() if self._affine_mat is not None else None

        pred_x, pred_y = prev_x, prev_y
        has_raw_pred = False
        if affine_m is not None and (abs(rdx) > 0.5 or abs(rdy) > 0.5):
            delta_cam = np.array([rdx, rdy], dtype=np.float64) @ affine_m
            pred_x = max(0.02, min(0.98, prev_x + float(delta_cam[0])))
            pred_y = max(0.02, min(0.98, prev_y + float(delta_cam[1])))
            has_raw_pred = True

        # One Euro Filter ＋ Raw Input 相補融合（未検出時は Raw Input で予測継続）
        now_perf = time.perf_counter()
        cam_x, cam_y = cx_px / w, cy_px / h
        is_predicted = False

        if best_val >= 0.45:
            # リフトオフ検出：Raw Inputがほぼ0なのにカメラが大きく動いた＝マウス持ち上げ戻し
            cam_jump = math.hypot(cam_x - prev_x, cam_y - prev_y)
            raw_mag = math.hypot(rdx, rdy)
            if raw_mag < 3.0 and cam_jump > 0.045:
                with self._lock:
                    self._liftoff_count += 1
                self._filter_x.reset(cam_x)
                self._filter_y.reset(cam_y)
                new_x, new_y = cam_x, cam_y
            else:
                # 正常検出時：Raw Input ペアを学習しつつ、高速移動時は予測とブレンド
                if raw_mag >= 12.0 and cam_jump >= 0.005 and cam_jump < 0.25:
                    with self._lock:
                        self._fusion_pairs.append((rdx, rdy, cam_x - prev_x, cam_y - prev_y))
                        if len(self._fusion_pairs) > 60:
                            self._fusion_pairs = self._fusion_pairs[-60:]
                        self._fit_affine_from_pairs()
                blended_x = (0.75 * cam_x + 0.25 * pred_x) if has_raw_pred else cam_x
                blended_y = (0.75 * cam_y + 0.25 * pred_y) if has_raw_pred else cam_y
                new_x = self._filter_x.filter(blended_x, now=now_perf)
                new_y = self._filter_y.filter(blended_y, now=now_perf)
            self._pred_streak = 0
        elif has_raw_pred and self._pred_streak < 90:
            # カメラ未検出（モニター裏・影・端見切れ）：Raw Input から「この辺」を予測補完
            new_x, new_y = pred_x, pred_y
            self._filter_x.reset(new_x)
            self._filter_y.reset(new_y)
            is_predicted = True
            self._pred_streak += 1
        else:
            new_x, new_y = prev_x, prev_y
            if self._pred_streak > 0:
                is_predicted = True

        # 手元ROI内のフレーム間差分エネルギー（微細振動・力みプロキシ）
        tw_r, th_r = (tmpl.shape[1], tmpl.shape[0]) if (tmpl is not None and tmpl.size > 0) else (36, 36)
        rx0 = max(0, min(w - tw_r, cx_px - tw_r // 2))
        ry0 = max(0, min(h - th_r, cy_px - th_r // 2))
        cur_roi = gray[ry0 : ry0 + th_r, rx0 : rx0 + tw_r]
        tremor = 0.0
        if prev_roi is not None and prev_roi.shape == cur_roi.shape:
            diff = cv2.absdiff(cur_roi, prev_roi)
            tremor = float(np.mean(diff))

        with self._lock:
            orient_deg = self._orientation_deg
        zone, offset_norm, in_home = classify_hand_zone(
            new_x, new_y, home_x, home_y, home_r, orientation_deg=orient_deg
        )
        ts_ms = int(time.time() * 1000)

        flush_lines: Optional[list[str]] = None
        log_path: Optional[Path] = None

        with self._lock:
            self._cur_x = new_x
            self._cur_y = new_y
            self._cur_zone = zone
            self._cur_offset = offset_norm
            self._cur_tremor = round(tremor, 2)
            self._cur_conf = round(best_val, 2)
            self._is_predicted = is_predicted
            self._cur_wrist_deg = wrist_deg_rel
            self._cur_wrist_pt = wrist_pt_norm
            self._cur_arm_pt = arm_pt_norm
            self._prev_roi_gray = cur_roi.copy()

            if self._recording and self._log_path:
                rec = {
                    "t": ts_ms,
                    "x": round(new_x, 4),
                    "y": round(new_y, 4),
                    "wx": round(wrist_pt_norm[0], 4) if wrist_pt_norm else None,
                    "wy": round(wrist_pt_norm[1], 4) if wrist_pt_norm else None,
                    "offset": offset_norm,
                    "zone": zone,
                    "in_home": in_home,
                    "tremor": round(tremor, 2),
                    "wrist_deg": wrist_deg_rel,
                    "predicted": is_predicted,
                }
                self._buffer.append(json.dumps(rec, separators=(",", ":")))
                self._sample_count += 1
                if len(self._buffer) >= 40:
                    flush_lines = self._buffer
                    self._buffer = []
                    log_path = self._log_path

        if flush_lines and log_path:
            with log_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(flush_lines) + "\n")

    def _capture_loop(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            self._error = "opencv-python がインストールされていません。"
            self._running = False
            return

        cap = cv2.VideoCapture(self._device_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self._device_index)
        if not cap.isOpened():
            self._error = f"カメラ {self._device_index} を開けませんでした。"
            self._running = False
            return

        # カメラ設定安定化（MJPG / 30fps / 自動WB抑制で色ズレ・ブラーを軽減）
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)

        try:
            while self._running:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                small = cv2.resize(frame, (320, 240))
                with self._lock:
                    self._latest_frame_bgr = small

                self._track_frame(small)

                # 約30fps（33ms間隔）に制御して低遅延かつ低CPU負荷を両立
                elapsed = time.perf_counter() - t0
                if elapsed < 0.033:
                    time.sleep(0.033 - elapsed)
        finally:
            cap.release()

    def get_preview_jpeg(self) -> Optional[bytes]:
        """ホーム円・現在追跡位置・ゾーンをオーバーレイ描画したJPEGバイト列を返す。"""
        import cv2  # type: ignore

        with self._lock:
            if self._latest_frame_bgr is None:
                return None
            img = self._latest_frame_bgr.copy()
            hx, hy, hr = self._home_x, self._home_y, self._home_radius
            cx, cy = self._cur_x, self._cur_y
            zone = self._cur_zone
            cal = self._calibrated
            tremor = self._cur_tremor
            wrist_deg = self._cur_wrist_deg
            wrist_pt = self._cur_wrist_pt
            arm_pt = self._cur_arm_pt
            is_pred = self._is_predicted
            pad_roi = list(self._pad_roi) if self._pad_roi else None
            ex_masks = [list(m) for m in self._exclude_masks]

        h, w = img.shape[:2]
        # パッド探索エリア（青枠）
        if pad_roi:
            cv2.rectangle(
                img,
                (int(pad_roi[0] * w), int(pad_roi[1] * h)),
                (int(pad_roi[2] * w), int(pad_roi[3] * h)),
                (248, 189, 56),
                2,
            )
        # 除外マスク（半透明赤＋枠）
        if ex_masks:
            overlay = img.copy()
            for m in ex_masks:
                p0 = (int(m[0] * w), int(m[1] * h))
                p1 = (int(m[2] * w), int(m[3] * h))
                cv2.rectangle(overlay, p0, p1, (80, 50, 220), -1)
                cv2.rectangle(img, p0, p1, (113, 113, 251), 1)
                cv2.putText(img, "MASK", (p0[0] + 3, p0[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        # ホームポジション円（緑）
        home_pt = (int(hx * w), int(hy * h))
        rad_px = int(hr * min(w, h))
        cv2.circle(img, home_pt, rad_px, (153, 211, 52), 2)
        cv2.drawMarker(img, home_pt, (153, 211, 52), cv2.MARKER_CROSS, 10, 1)

        if cal:
            cur_pt = (int(cx * w), int(cy * h))
            if is_pred:
                color = (36, 191, 251)  # 予測補完中はアンバー（黄）
            else:
                color = (153, 211, 52) if zone == "home" else (133, 113, 251)
            cv2.line(img, home_pt, cur_pt, color, 1)
            cv2.circle(img, cur_pt, 7 if is_pred else 6, color, 2)
            # 手首角度（前腕 -> 手首点 -> 手中心）の骨格ラインを描画
            if (not is_pred) and wrist_pt and arm_pt:
                wp = (int(wrist_pt[0] * w), int(wrist_pt[1] * h))
                ap = (int(arm_pt[0] * w), int(arm_pt[1] * h))
                cv2.line(img, ap, wp, (36, 191, 251), 2)
                cv2.line(img, wp, cur_pt, (248, 189, 56), 2)
                cv2.circle(img, wp, 4, (36, 191, 251), -1)
            w_txt = f" | wrist:{wrist_deg:+.0f}deg" if wrist_deg is not None else ""
            pred_tag = " [PRED]" if is_pred else ""
            cv2.putText(
                img,
                f"{zone.upper()}{pred_tag}{w_txt}",
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                img,
                "Click mouse to set HOME",
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (36, 191, 251),
                1,
                cv2.LINE_AA,
            )

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return bytes(buf) if ok else None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "recording": self._recording,
                "device_index": self._device_index,
                "calibrated": self._calibrated,
                "home_x": round(self._home_x, 3),
                "home_y": round(self._home_y, 3),
                "home_radius": round(self._home_radius, 3),
                "current_x": round(self._cur_x, 3),
                "current_y": round(self._cur_y, 3),
                "current_zone": self._cur_zone,
                "current_offset": self._cur_offset,
                "current_tremor": self._cur_tremor,
                "current_wrist_deg": self._cur_wrist_deg,
                "tracking_conf": self._cur_conf,
                "is_predicted": self._is_predicted,
                "fusion_ready": self._affine_mat is not None,
                "liftoff_count": self._liftoff_count,
                "orientation_deg": self._orientation_deg,
                "orientation_auto": self._orientation_auto,
                "sample_count": self._sample_count,
                "pad_roi": self._pad_roi,
                "exclude_masks": self._exclude_masks,
                "has_ref_image": HANDCAM_REF_IMAGE.exists(),
                "error": self._error,
            }


def load_handcam_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """手元カメラ記録 JSONL を読み込む。"""
    samples: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return samples
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return samples
