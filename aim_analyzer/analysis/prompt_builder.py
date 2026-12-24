"""AI（ChatGPT / Gemini / Claude等）へそのまま投げられる分析相談プロンプト自動生成モジュール"""

from __future__ import annotations

from typing import Any


def build_ai_coaching_prompt(
    dashboard_data: dict[str, Any],
    template: str = "full",
    scenario_filter: str = "ALL",
) -> str:
    """
    ダッシュボードの分析結果から、AIへそのまま貼り付けて深い相談ができる
    構造化マークダウンプロンプトを生成する。
    template:
      - "full": 総合分析＆練習メニュー相談
      - "latest": 直前プレイ vs 過去平均の振り返り
      - "condition": 好調要因（Cohen's d）＆疲労・コンディション分析
    """
    summary = dashboard_data.get("summary") or {}
    latest = dashboard_data.get("latest_comparison") or {}
    gvb = dashboard_data.get("good_vs_bad") or {}
    bias = dashboard_data.get("bias_8dir") or {}
    fatigue = dashboard_data.get("fatigue") or {}
    settings = dashboard_data.get("settings_comparison") or {}

    target_title = (
        scenario_filter
        if scenario_filter and scenario_filter != "ALL"
        else (latest.get("scenario") if template == "latest" and latest.get("ready") else "全シナリオ総合")
    )

    lines: list[str] = []
    lines.append("あなたはFPS（KovaaK's / VALORANT）の専門エイムコーチ兼データアナリストです。")
    lines.append("以下は私のローカル自己分析ツールで記録した実測データ（KovaaK'sリザルト＋Windows Raw Input操作ログ）です。")
    lines.append("※画面映像やターゲット軌道そのものは含まれないため、数値から確実に言える傾向と、プレイ時に確認すべき仮説を明確に分けて分析してください。")
    lines.append("")
    lines.append(f"## 分析対象：{target_title}")
    lines.append(
        f"- 対象ラン数: {summary.get('run_count', 0)}ラン / 解析イベント数: {summary.get('event_count', 0)}件"
        f" / 平均スコア: {summary.get('avg_score', '-')} / 平均命中率: {summary.get('hit_rate', '-')}% / 平均TTK: {summary.get('avg_ttk_ms', '-')}ms"
    )
    lines.append("")

    # 1. 最新プレイ vs 過去平均＆自己ベスト
    if latest.get("ready") and template in ("full", "latest"):
        sc = latest["score"]
        acc = latest["accuracy"]
        ttk = latest["ttk_ms"]
        lines.append(
            f"### 1. 最新プレイ vs 同一シナリオ過去平均（{latest['scenario']} / {latest.get('aim_category_label', '')}）"
        )
        lines.append(
            f"- スコア: 今回 {sc['latest']}（過去平均 {sc.get('past_avg', '-')} / 差分 {sc.get('diff', '-')} / 自己ベスト {sc['best']}）"
        )
        if acc.get("latest") is not None:
            lines.append(
                f"- 命中率: 今回 {acc['latest']}%（過去平均 {acc.get('past_avg', '-')}% / 差分 {acc.get('diff', '-')}%）"
            )
        if ttk.get("latest") is not None:
            lines.append(
                f"- 平均TTK: 今回 {ttk['latest']}ms（過去平均 {ttk.get('past_avg', '-')}ms / 差分 {ttk.get('diff', '-')}ms）"
            )
        m_diffs = latest.get("metric_diffs") or []
        if m_diffs:
            lines.append("- 操作指標（今回 vs 過去平均）:")
            for m in m_diffs:
                diff_str = f"{m['diff']:+}{m['unit']}" if m.get("diff") is not None else "初回"
                past_str = f"{m['past_avg']}{m['unit']}" if m.get("past_avg") is not None else "-"
                lines.append(f"  - {m['label']}: 今回 {m['latest']}{m['unit']}（過去平均 {past_str} / 差 {diff_str}）")
        lines.append("")

    # 2. 9つのコア操作指標サマリー
    metrics_map = summary.get("metrics") or {}
    if metrics_map and template in ("full", "latest"):
        lines.append("### 2. 操作指標サマリー（対象期間平均 ± SD）")
        for m in metrics_map.values():
            if m.get("mean") is not None:
                lines.append(f"- {m['label']}: {m['mean']}{m['unit']} (SD ±{m['sd']}{m['unit']}, n={m['n']})")
        lines.append("")

    # 3. 方向別バイアス（上位5方向）
    sectors = [s for s in (bias.get("sectors") or []) if s.get("count", 0) >= 2]
    if sectors and template in ("full", "latest"):
        top_os = sorted(sectors, key=lambda x: x["overshoot_rate_pct"], reverse=True)[:5]
        lines.append(f"### 3. 方向別バイアス（{bias.get('num_bins', 16)}方向・オーバーシュート率上位5方向）")
        for s in top_os:
            lines.append(
                f"- {s['sector']}方向 (n={s['count']}): オーバーシュート率 {s['overshoot_rate_pct']}% / 到達時間 {s['avg_duration_ms']}ms / 直線率 {s['avg_path_efficiency']}"
            )
        lines.append("")

    # 4. 好調要因ランキング（Cohen's d）
    if gvb.get("ready") and template in ("full", "condition"):
        lines.append(f"### 4. 好調群（上位20%, n={gvb['good_count']}）vs 不調群（下位20%, n={gvb['bad_count']}）効果量ランキング")
        for r in (gvb.get("ranking") or [])[:6]:
            lines.append(
                f"- {r['label']}: Cohen's d = {r['cohens_d']:+.2f}（効果:{r['effect_size']} / 好調 {r['good_mean']}{r['unit']} vs 不調 {r['bad_mean']}{r['unit']}）"
            )
        lines.append("")

    # 5. 経過時間・疲労先行指標 ＆ コンディション別
    if fatigue.get("ready") and template in ("full", "condition"):
        leads = fatigue.get("leading_indicators") or []
        if leads:
            lines.append("### 5. 経過時間による崩れ始め（先行指標）")
            for l in leads[:4]:
                lines.append(f"- {l['message']}（最大悪化Z: {l['max_degradation_z']}）")
        bd = fatigue.get("condition_breakdown") or {}
        hf = bd.get("hand_feel") or []
        ef = bd.get("eye_fatigue") or []
        if hf or ef:
            lines.append("### コンディション別パフォーマンス")
            if hf:
                lines.append("- 手の感覚別: " + " / ".join(
                    f"{r['tag_value']}(スコア:{r['avg_score']}, ブレ:{r['avg_on_shot_drift_px']}px)" for r in hf
                ))
            if ef:
                lines.append("- 眼精疲労別: " + " / ".join(
                    f"Lv{r['tag_value']}(スコア:{r['avg_score']}, 微調整:{r['avg_micro_ms']}ms)" for r in ef
                ))
        lines.append("")

    # 6. 感度・クロスヘア設定別（上位3件）
    sens_rows = (settings.get("sensitivity") or [])[:3]
    if sens_rows and template == "full":
        lines.append("### 6. 感度別パフォーマンス（上位3設定）")
        for r in sens_rows:
            lines.append(
                f"- {r['setting']} ({r['run_count']}ラン): 平均命中率 {r['avg_accuracy']}% / 平均TTK {r['avg_ttk_ms']}ms"
                + (f" / オーバー率 {r['avg_overshoot_pct']}%" if r.get("avg_overshoot_pct") is not None else "")
            )
        lines.append("")

    # AIへの依頼セクション
    lines.append("## あなた（AI）へのお願い")
    if template == "latest":
        lines.append("1. 今回のプレイが過去平均と比べて何が良く、何が課題になっているかを数値ベースで整理してください。")
        lines.append("2. 方向バイアスや操作指標から推測できる「次の数ランで意識して検証すべきポイント」を2つだけ提案してください。")
    elif template == "condition":
        lines.append("1. 好調群と不調群の差（Cohen's d）から、私のパフォーマンスを最も左右している操作要因を特定してください。")
        lines.append("2. 崩れ始めの先行指標とコンディション傾向から、ベストな練習時間・休憩タイミング・ウォームアップ方針を提案してください。")
    else:
        lines.append("1. 数値から読み取れる私のAIMの「明確な強み」と「改善余地が大きい癖」を整理してください。")
        lines.append("2. 映像がない前提を踏まえ、実際のプレイ中に自分で確認すべきチェックポイント（仮説）を挙げてください。")
        lines.append("3. 今のデータ傾向に合う、次回の練習テーマ（意識するポイント・取り組むべきシナリオ系統）を具体的に提案してください。")

    return "\n".join(lines).strip() + "\n"
