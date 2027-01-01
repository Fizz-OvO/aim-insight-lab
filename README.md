# AIM Insight Lab

**「結果（命中・スコア・TTK）」「操作の質（マウス・キー入力）」「手元フォーム（Webカメラ）」「コンディション」**を統合し、自分のAIMの癖・方向別バイアス・好調の再現要因・疲労による崩れ始めを客観的に可視化するローカル自己分析ツールです。

詳細設計書は [docs/architecture.md](docs/architecture.md) を参照してください。

---

## 主な機能

1. **Windows Raw Input API 軽量ロガー ＆ 自動監視**（`aim_analyzer/logger/raw_input.py`）
   - `WM_INPUT`（`RIDEV_INPUTSINK`）を用いて、ゲームプレイ中のマウス移動（`dx`, `dy`）・クリック・主要キー入力（WASD / CTRL / SHIFT / SPACE 等）をミリ秒精度でバックグラウンド記録。
   - KovaaK's / VALORANT の起動・終了を自動検知して計測開始・停止します（古いログは自動 gzip 圧縮）。
2. **KovaaK's Stats CSV 自動スキャン ＆ タイムスタンプ突合**（`aim_analyzer/parsers/kovaaks_scanner.py`）
   - KovaaK's の Stats フォルダを定期監視し、プレイ終了と同時に新しい CSV（UTF-8 / UTF-16 自動判定）を取り込んでダッシュボードをライブ自動更新します。
3. **信号処理 ＆ 3フェーズ動作解析（9つのコア指標）**（`aim_analyzer/analysis/`）
   - Savitzky-Golay / Butterworth 平滑化と物理単位（`deg` / `cm/360`）正規化を適用。
   - 初動（Ballistic）／微調整（Micro-Correction）／射撃（Confirm ±25ms）に分割し、直線率・8/16方向バイアス・オーバー/アンダーシュート率・微調整時間＆往復回数・躍度（Jerk RMS）・射撃時ブレ（動的シナリオ対応）・確認猶予・切り返し遅延・速度安定度を算出します。
4. **好調要因 自動特定（Cohen's d）＆ 崩れ始め検知**（`aim_analyzer/analysis/factor_finder.py`）
   - スコア上位20% vs 下位20%の効果量（Cohen's d）をランキング表示（全期間 / 直近30日 / 直近50ラン / 成長トレンド残差モード切替対応）。
   - 10分刻みの経過時間 × 10秒コンディションタグで疲労による先行指標の悪化を可視化します。
5. **手元カメラ連携（MediaPipe GPU 30fps ＆ マウスパッド2Dマップ）**（`aim_analyzer/web/static/handcam_mp.js`, `aim_analyzer/analysis/handcam_analysis.py`）
   - ブラウザ内 MediaPipe Hand Landmarker（GPU / 30fps）で人差し指と中指の付け根の中点および手首を追跡。
   - カメラ向き自動判別（0° / 90° / 180° / 270°）、ドラッグによるマウスパッド範囲選択、実マウスパッドと同じ縦横比での 2D 命中率・テンション（Jerk）・ブレ・手首比率マップ、ホーム内外5ゾーン比較、手首 vs 腕（Arm / Wrist）寄与率分析を搭載。
   - モニター裏などで手が未検出になった区間は、直前・直後の座標と Raw Input（`dx`, `dy`）の 2×2 アフィン変換＋ブリッジ補正で自動補完します。
6. **Phase 3 拡張機能 ＆ AI相談エクスポート**
   - ラン内3分割（序盤/中盤/終盤）、30分自動セッション区切り、デバイス変更マイルストーン縦線表示、VALORANT WASD×射撃／CTRL 同期ズレ解析＆バースト前後3秒クリップ抽出。
   - 外部AIへそのまま渡せる分析プロンプト自動生成と生ログ込み JSON / CSV エクスポート機能を搭載。
7. **伸び悩み検知**（`aim_analyzer/analysis/progress.py`）
   - シナリオごとに日単位中央値（log score）の Theil–Sen 傾きと95%区間を出し、成長中／鈍化／停滞疑い／判定保留／データ不足を Deep Dive に表示。判定には10日分・21日以上の期間が必要で、「停滞疑い」は停滞の証明ではありません。
   - 感度は Sens Scale が Valorant 等でも cm/360 に換算します（換算できない場合は既定値で埋めず不明扱い）。
   - Raw Input ログには受信間隔診断用の `t_us`（µs精度）も記録します。間引きの実測は `python scripts/check_raw_interval.py data\raw_logs\raw_XXXX.jsonl` で確認できます（中央値約8msなら間引きの疑い）。
8. **ベンチマーク比較**（`aim_analyzer/analysis/benchmark.py`）
   - KovaaK'sシナリオごとに自己ベスト（PB）基準のランク帯、次ランクまであと何%、直近中央値、サンプル数を Deep Dive に表示します。セット全体のランクは最低シナリオ基準で、次ランクまでの%も出します。3ラン未満は判定しません。総合Energy等の公式集計は未対応です。
   - evxlプロフィールURLを設定ドロワーに保存するとリンク表示できます（スクレイピングはしません）。
   - 基準表は自動取得・同梱しません（再配布可否が不明なため）。出典を確認した閾値を `data/benchmarks/*.json` に置いてください。形式は `benchmarks/voltaic_s5_5.template.json` をコピーし、`retrieved_at` とシナリオ名（完全一致）・閾値を埋める形です。ティアごとに表を分け（例: Beginnerは Iron〜Gold、Intermediateは Platinum〜Master、Advancedは Grandmaster〜Celestial）、`ranks` と `thresholds` の件数を揃えてください。

9. **マウスパッド使用域マップ**（`aim_analyzer/analysis/pad_usage.py`）
   - handcam射撃位置（滞在時間ではありません）から、使用率ヒートマップ、実効使用域（5–95パーセンタイル）、左右/奥手前の偏り、端（外周10%）への張り付き率、日間比較を Deep Dive に表示します。30イベント未満は判定しません。
   - 設定ドロワーでパッド実寸（横・縦cm）を入れると cm 換算し、現在の cm/360 で180度振り向きに必要な横移動量に対する目安も出します（リフト前提なら使用域が狭くても問題とは限りません）。

10. **VALORANT .vrf連携**（`aim_analyzer/analysis/vrf.py`）
   - .vrf の解析自体は同梱しません。設定ドロワーで .vrfフォルダ（例: `%LOCALAPPDATA%\VALORANT\Saved\Demos`）、外部パーサーコマンド（ValorantReplayParser の CliReader 等。`{input}` と `{output}` を含む形式。例: `dotnet CliReader.dll export {input} -o {output} -p default`）、本人subject（UUID）を設定し、Deep Dive の「.vrfを取り込む」を押すと、パーサーを別プロセスで実行して本人スタッツ（マップ、勝敗・スコア、K/D、HS率、停止率）を `data/vrf/` にキャッシュ表示します。
   - 本人特定は subject 照合のみで、不一致の試合は集計から除外します（.vrf 内に Riot ID 文字列はありません）。subject の値はキャッシュJSONに保存しません。
   - パーサー未設定・失敗・タイムアウト時は本体を落とさず、ファイル単位でエラーを表示します。HS率は着弾点と武器ダメージ表からの推定、停止率は射撃時刻の移動速度が小さい割合です。感度・DPI は .vrf に含まれません。vrfkit はパッチ13.06まで確認済みのため未使用です。

11. **感度候補**（`aim_analyzer/analysis/sensitivity_candidates.py`）
   - 「最適感度」は断定しません。現在感度（cm/360）に対する±5%/±10%を「次にA/Bで試す候補」として、根拠（感度履歴のシナリオ調整済み比較・オーバー/アンダーシュート信号）・期待される変化・判定方法（ABBA順序、条件ごとの必要ラン数・日数）付きで Deep Dive に表示します。候補はそのまま感度A/Bテストの条件として使える形です。
   - 現在感度のデータが10ラン未満・3日分未満の場合は候補を出さず、必要なデータ量を表示します。観察データでは感度の因果は言えないため、履歴比較は交絡ありの参考値です。

---

## 動作環境

- Windows 10 / 11（64bit）
- Python 3.10 以上
- モダンブラウザ（Chrome / Edge 等：手元カメラ MediaPipe GPU 推論用）

---

## セットアップ＆起動手順

### 1. リポジトリのクローン ＆ 依存パッケージのインストール
```powershell
git clone https://github.com/Fizz-OvO/aim-insight-lab.git
cd aim-insight-lab
pip install -r requirements.txt
```

### 2. 起動方法
- **ワンクリック起動（推奨）**: `start_aim_analyzer.bat` をダブルクリック
  - Raw Input をゲーム最前面時にも取得できるよう自動で管理者権限に昇格し、サーバー起動後にブラウザ（`http://127.0.0.1:8000`）を自動で開きます。
- **コマンドから起動**:
  ```powershell
  python scripts/run_server.py
  ```

初回は右上の設定ドロワーから **「デモデータ生成」** を押すと、サンプルデータですべてのグラフ・2Dマップ・3フェーズ軌跡ビューアをすぐに確認できます。

### 3. 自動テストの実行
```powershell
python -m unittest discover -s tests -v
```

---

## セキュリティ・脅威モデル（ローカル専用設計）

本ツールは **単一ユーザーのローカルPC上（`127.0.0.1` / `localhost`）でのみ動作するデスクトップ分析ツール** として設計しています。

- **防御対象**:
  - 外部ネットワーク露出（`scripts/run_server.py` は loopback 以外のバインドを拒否）
  - 悪性Webサイト経由の DNS Rebinding / CSRF（`Host` / `Origin` / `Referer` 検証 ＋ 起動時ワンタイムトークン `X-AIM-Token` の状態変更API必須化）
  - 巨大ペイロードによるメモリ・ディスク圧迫（受信前の `Content-Length` およびストリーム累計バイト数上限 `413`）
  - アップロードファイル名・`session_id` のパストラバーサル、HTMLエスケープによる XSS
- **信頼境界（非対象 ＆ 制約）**:
  - 同一 Windows アカウント権限で動作するローカルプロセス（同アカウントならローカルの `data/aim_analyzer.db` を直接参照できるため、ログイン認証画面は設けていません）
  - `start_aim_analyzer.bat` の管理者権限昇格は、Windows UIPI の制約により管理者権限ゲーム（KovaaK's / VALORANT 等）の最前面時に `WM_INPUT` を取得するために使用します。サーバープロセス自体が管理者権限で動作するため、同一PC上の標準権限プロセスとの権限境界は存在します（API に任意コマンド実行や任意パス操作は設けておらず、影響範囲は `data/` 内のツールデータに限定されます。将来的な完全分離にはロガーのみ昇格する2プロセス分離が必要です）。

