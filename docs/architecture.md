# AIM自己分析＆好調要因特定ツール 詳細設計書

## 1. システム概要と目的
本ツールは、**「結果（命中・スコア・TTK）」「操作の質（マウス・キー入力）」「状況・コンディション」**の3軸を統合し、プレイヤー自身のAIMの癖・状況別の強み／弱み・好調を再現するための要因を自動特定するローカル自己分析システムである。

### フェーズ別ロードマップ（ハイブリッド構成）
- **Phase 1（MVP）**：KovaaK's Stats CSV ＋ Windows Raw Input ログを取り込み、動作セグメンテーション・9つのコア指標算出・可視化ダッシュボードを構築する。
- **Phase 2（好調要因特定・崩れ検知）**：セッションごとの10秒コンディションタグ入力を追加し、好調群（上位20%）vs 不調群（下位20%）の自動差分抽出（Cohen's d）および経過時間×コンディションによる崩れ始め（先行指標）検知を実装する。
- **Phase 3（将来拡張：実戦統合・VALORANT録画解析）**：VALORANT等の実戦録画（MP4等）と同時記録したRaw Inputログ、または録画フレーム解析（キルログ・クロスヘア・撃ち合い区間・ストッピング/しゃがみ状態）を共通イベントスキーマへ取り込み、「練習と実戦のギャップ」を同一画面で比較可能にする。

---

## 2. システム全体アーキテクチャ

```mermaid
flowchart TD
    subgraph Input["A. データ収集・入力層"]
        RI["Windows Raw Input ロガー\n(ctypes / WM_INPUT)"]
        PW["プロセス監視\n(KovaaK's / VALORANT 自動検知)"]
        KV["KovaaK's Stats CSV パーサー"]
        VL["Phase 3: VALORANT 録画解析アダプター\n(OpenCV / 撃ち合い抽出)"]
        TAG["10秒コンディション入力UI"]
    end

    subgraph Storage["B. 統一データ基盤 (SQLite)"]
        DB[("aim_analyzer.db\nsessions / runs / events / raw_chunks")]
    end

    subgraph Engine["C. 分析エンジン (Python / NumPy / SciPy)"]
        SEG["動作セグメンテーション\n(Ballistic / Micro-Correction / Confirm)"]
        MET["9つのコア指標算出"]
        FAC["好調要因特定 (Cohen's d)\n＆ 崩れ始め先行指標検知"]
    end

    subgraph UI["D. 可視化ダッシュボード (FastAPI + Web UI)"]
        DASH["サマリー & 9指標カード"]
        RADAR["8方向バイアス・レーダー"]
        RANK["好調 vs 不調 差分ランキング"]
        FATIGUE["経過時間 × コンディション推移"]
        TRAJ["単一イベント軌跡・速度プロファイル"]
    end

    PW --> RI
    RI --> DB
    KV --> DB
    VL -. Phase 3 .-> DB
    TAG --> DB
    DB --> SEG --> MET --> DB
    DB --> FAC --> UI
```

---

## 3. 統一イベントスキーマ（練習・実戦共通）

Phase 1〜3 を通じて一貫した分析を行うため、すべてのエイム動作イベントは以下の統一JSON構造（SQLite上では検索用カラム＋JSONカラムでハイブリッド格納）に従う。

```json
{
  "event_id": "20261224_160512_042",
  "source": "aim_trainer",
  "meta": {
    "session_id": "sess_001",
    "timestamp_ms": 1798095912042,
    "elapsed_min": 18.5,
    "tags": {
      "eye_fatigue": 2,
      "hand_feel": "light",
      "warmup": true,
      "focus_tag": "relaxed",
      "note": ""
    }
  },
  "input_metrics": {
    "direction_deg": 42.0,
    "direction_sector": "NE",
    "path_efficiency": 0.94,
    "peak_velocity": 1840.2,
    "overshoot_px": 14.5,
    "undershoot_px": 0.0,
    "overshoot_ratio": 0.12,
    "undershoot_ratio": 0.0,
    "micro_correction_ms": 82.0,
    "reversal_count": 1,
    "jerk_rms": 124.8,
    "on_shot_drift_px": 1.8,
    "on_shot_drift_deg": 185.0,
    "confirm_time_ms": 34.0,
    "reversal_latency_ms": 48.0,
    "tracking_velocity_sd": 95.4
  },
  "context": {
    "scenario": "target_switch_medium",
    "distance_band": null,
    "initial_angle_deg": null,
    "stopped_before_shot": null,
    "crouched": null,
    "video_path": null,
    "video_timestamp_sec": null
  },
  "outcome": {
    "hit": true,
    "ttk_ms": 312.0,
    "run_score": 112.5,
    "run_score_percentile": 0.88
  }
}
```

### SQLite テーブル設計
1. `sessions`：セッション単位のメタ情報（開始/終了時刻、対象アプリ、10秒コンディションタグ）
2. `runs`：KovaaK's の1プレイ（CSVファイル1件）または実戦の1マッチ/1ラウンド単位の集計結果
3. `events`：切り出された1回のエイム動作（上記統一スキーマの各フィールド＋軌跡サマリーJSON）
4. `raw_log_files`：記録されたRaw Inputバイナリ/JSONLファイルのメタ情報と紐付け状態

---

## 4. 動作セグメンテーションと9つのコア指標の定義

### 4.1 動作セグメンテーション（3フェーズ分割）
連続するマウス移動 `(t, dx, dy)` およびクリック・キーイベントから、以下の手順で1回のエイム動作（Event）を切り出す。
1. **リサンプリング・平滑化**：不均等間隔のRaw Inputを 1ms 等間隔グリッドへ補間し、Savitzky-Golay / ガウシアン平滑化で速度 $v(t)$、加速度 $a(t)$、躍度 $j(t)$ を算出。
2. **イベント境界の抽出**：
   - **クリック型（フリック／ターゲットスイッチ）**：左クリック押下（射撃）時刻 $t_{\text{shot}}$ をアンカーとし、直前の静止／速度極小点（または前回の射撃終了点）を動作開始 $t_{\text{start}}$、$t_{\text{shot}} + 25\text{ms}$ を終了 $t_{\text{end}}$ とする。
   - **トラッキング型**：連続移動区間において方向反転（速度ベクトルの内積が負）または一定時間窓（例：500ms〜1000ms）ごとにセグメント化。
3. **3フェーズ分割**：
   - **初動フェーズ（Ballistic）**：$t_{\text{start}} \to t_{\text{ballistic\_end}}$（最高速度 $v_{\text{peak}}$ を記録後、速度が $0.25 \cdot v_{\text{peak}}$ 以下に減速、または進行方向に対して逆向きの速度成分が発生した瞬間）
   - **微調整フェーズ（Micro-Correction）**：$t_{\text{ballistic\_end}} \to t_{\text{shot}}$
   - **射撃フェーズ（Confirm）**：$[t_{\text{shot}} - 25\text{ms}, t_{\text{shot}} + 25\text{ms}]$

### 4.2 9つのコア指標
| # | 指標名 | フィールド名 | 算出定義 |
|---|---|---|---|
| 1 | 直線率 | `path_efficiency` | 始点〜射撃点の直線距離 $\div$ 実際の総移動距離（0〜1、1に近いほど無駄がない） |
| 2 | 8方向バイアス | `direction_deg`, `direction_sector` | 始点→終点ベクトル角度を8方位（E, NE, N, NW, W, SW, S, SE）に分類し、方向別のオーバーシュート率・到達時間を集計 |
| 3 | オーバー／アンダーシュート率 | `overshoot_px`, `undershoot_px`, `overshoot_ratio`, `undershoot_ratio` | 初動主軸ベクトルへの射影成分について、微調整フェーズで逆方向に戻った量（オーバー）と同方向に足した量（アンダー）を初動移動距離で正規化 |
| 4 | 微調整時間 ＆ 往復回数 | `micro_correction_ms`, `reversal_count` | $t_{\text{shot}} - t_{\text{ballistic\_end}}$（ms）および微調整区間内で主軸方向速度の符号が反転した回数 |
| 5 | 躍度（Jerk RMS） | `jerk_rms` | 加速度の時間微分（躍度）の二乗平均平方根 $\sqrt{\frac{1}{N}\sum \|j(t)\|^2}$（力み・引っかかり指標） |
| 6 | 射撃時ブレ | `on_shot_drift_px`, `on_shot_drift_deg` | 射撃前後 $\pm 25\text{ms}$ 区間の総微小移動量（px）およびズレ方向（度） |
| 7 | 確認猶予 | `confirm_time_ms` | 速度が静止閾値以下に収束してから射撃入力が起きるまでの時間（短すぎ＝焦り撃ち、長すぎ＝見すぎ） |
| 8 | 切り返し遅延 | `reversal_latency_ms` | 急な方向反転（符号変化）から逆方向へ一定速度で再加速が安定するまでの時間（ms） |
| 9 | 速度の安定度 | `tracking_velocity_sd` | トラッキング（または中速維持）区間における移動速度の標準偏差 |

---

## 5. 好調要因自動特定ロジック（Phase 2）

### 5.1 好調群 vs 不調群の差分ランキング（Cohen's d）
同一シナリオ（または全体フィルタ）の蓄積データを、ラン単位のスコア上位20%（好調群 $G_{\text{high}}$）と下位20%（不調群 $G_{\text{low}}$）に分割する。各指標 $m$ についてプール標準偏差を用いた効果量（Cohen's d）を算出する：

$$d = \frac{\mu_{\text{high}} - \mu_{\text{low}}}{s_{\text{pooled}}}, \quad s_{\text{pooled}} = \sqrt{\frac{(n_1 - 1)s_1^2 + (n_2 - 1)s_2^2}{n_1 + n_2 - 2}}$$

$|d|$ の降順にランキング表示し、効果の大きさ（大: $\ge 0.8$, 中: $\ge 0.5$, 小: $\ge 0.2$）と方向（「好調時は微調整時間が短い」等の日本語インサイト）を自動生成する。

### 5.2 崩れ始め検知（先行指標分析）
- セッション開始からの経過時間（0-10分, 10-20分, 20-30分...）ごとに各指標とスコアの平均推移（Zスコア化）を算出する。
- スコアが明確に低下し始める時間帯より**前の時間帯**で悪化（ベースライン比で $|z| \ge 0.5$ 悪化）する指標を「崩れ始めの先行指標」として自動検出し、コンディションタグ（例：`eye_fatigue >= 4` や `hand_feel == "heavy"`）とのクロス集計で警告する。

---

## 6. Phase 3 拡張設計：VALORANT 録画読み込み＆実戦統合
`aim_analyzer/parsers/base.py` の `BaseIngestAdapter` を継承する形で `ValorantVideoAdapter`（`aim_analyzer/parsers/valorant_video.py`）の土台を最初から用意する。
- **入力**：VALORANT 録画ファイル（`.mp4` / `.mkv`）＋ 任意で同時記録された Raw Input ログ（`.jsonl`）
- **連携項目（統一スキーマ `context` / `outcome` へのマッピング）**：
  - `source = "valorant_match"`
  - `context.distance_band`（近・中・遠距離）
  - `context.stopped_before_shot`（Raw Input の WASD キー離上タイミングと射撃時刻の差分から自動判定可能！）
  - `context.crouched`（しゃがみキー入力有無）
  - `context.video_path`, `context.video_timestamp_sec`（ダッシュボードから該当クリップ時刻を確認可能）
- これにより、KovaaK's の `aim_trainer` データと VALORANT の `valorant_match` データを同一の9指標・Cohen's dエンジンで直接比較し、「練習では出ているのに実戦で崩れる指標（例：ストッピング直後の On-Shot Drift 悪化など）」を可視化できる。
