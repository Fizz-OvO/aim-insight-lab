"""ローカルダッシュボード Webサーバー起動スクリプト"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn


def _is_port_open(host: str, port: int) -> bool:
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((connect_host, port), timeout=0.3):
            return True
    except OSError:
        return False


def _open_browser_when_ready(host: str, port: int, timeout_sec: float = 15.0) -> None:
    """サーバーのポートが待ち受け状態になったら自動で既定ブラウザを開く。"""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{connect_host}:{port}"
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if _is_port_open(host, port):
            webbrowser.open(url)
            return
        time.sleep(0.25)


def main() -> None:
    parser = argparse.ArgumentParser(description="AIM自己分析ダッシュボードを起動します。")
    parser.add_argument("--host", default="127.0.0.1", help="バインドホスト（既定: 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="ポート番号（既定: 8000）")
    parser.add_argument("--reload", action="store_true", help="開発用オートリロードを有効化")
    parser.add_argument("--no-browser", action="store_true", help="起動時にブラウザを自動で開かない")
    args = parser.parse_args()

    # ローカル専用ツールの安全境界として loopback 以外のバインドを禁止
    allowed_hosts = {"127.0.0.1", "localhost", "::1"}
    if args.host.strip().lower() not in allowed_hosts:
        print(
            f"[ERROR] セキュリティ上の理由により、バインドホストは {sorted(allowed_hosts)} のみ許可されています: {args.host}",
            file=sys.stderr,
        )
        sys.exit(2)

    url = f"http://{args.host}:{args.port}"

    # すでに起動中ならそのままブラウザだけ開く
    if _is_port_open(args.host, args.port):
        print(f"AIM Insight Lab はすでに起動中です: {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return

    print(f"AIM Insight Lab ダッシュボード起動中: {url}")
    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, args.port),
            daemon=True,
        ).start()

    uvicorn.run(
        "aim_analyzer.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
