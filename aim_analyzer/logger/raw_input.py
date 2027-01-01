"""Windows Raw Input API (WM_INPUT) による軽量バックグラウンド操作ロガー"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from aim_analyzer.config import RAW_LOG_DIR, TRACKED_VIRTUAL_KEYS, ensure_data_dirs
from aim_analyzer.logger.raw_io import compress_old_raw_logs, load_raw_jsonl

# Win32 定数
WM_INPUT = 0x00FF
WM_QUIT = 0x0012
RIM_TYPEMOUSE = 0
RIM_TYPEKEYBOARD = 1
RID_INPUT = 0x10000003
RIDEV_INPUTSINK = 0x00000100
HWND_MESSAGE = ctypes.c_void_p(-3)

# マウスボタンフラグ
RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020

# キーボードフラグ
RI_KEY_BREAK = 0x0001  # キー離上

if sys.platform == "win32":
    import ctypes.wintypes as wt

    class RAWINPUTDEVICE(ctypes.Structure):
        _fields_ = [
            ("usUsagePage", wt.USHORT),
            ("usUsage", wt.USHORT),
            ("dwFlags", wt.DWORD),
            ("hwndTarget", wt.HWND),
        ]

    class RAWINPUTHEADER(ctypes.Structure):
        _fields_ = [
            ("dwType", wt.DWORD),
            ("dwSize", wt.DWORD),
            ("hDevice", wt.HANDLE),
            ("wParam", wt.WPARAM),
        ]

    class _RAWMOUSE_BUTTONS(ctypes.Structure):
        _fields_ = [
            ("usButtonFlags", wt.USHORT),
            ("usButtonData", wt.USHORT),
        ]

    class _RAWMOUSE_UNION(ctypes.Union):
        _fields_ = [
            ("ulButtons", wt.ULONG),
            ("buttons", _RAWMOUSE_BUTTONS),
        ]

    class RAWMOUSE(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [
            ("usFlags", wt.USHORT),
            ("u", _RAWMOUSE_UNION),
            ("ulRawButtons", wt.ULONG),
            ("lLastX", wt.LONG),
            ("lLastY", wt.LONG),
            ("ulExtraInformation", wt.ULONG),
        ]

    class RAWKEYBOARD(ctypes.Structure):
        _fields_ = [
            ("MakeCode", wt.USHORT),
            ("Flags", wt.USHORT),
            ("Reserved", wt.USHORT),
            ("VKey", wt.USHORT),
            ("Message", wt.UINT),
            ("ExtraInformation", wt.ULONG),
        ]

    class _RAWINPUT_DATA(ctypes.Union):
        _fields_ = [
            ("mouse", RAWMOUSE),
            ("keyboard", RAWKEYBOARD),
        ]

    class RAWINPUT(ctypes.Structure):
        _fields_ = [
            ("header", RAWINPUTHEADER),
            ("data", _RAWINPUT_DATA),
        ]

    WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM
    )

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.UINT),
            ("style", wt.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wt.HINSTANCE),
            ("hIcon", wt.HICON),
            ("hCursor", wt.HANDLE),
            ("hbrBackground", wt.HBRUSH),
            ("lpszMenuName", wt.LPCWSTR),
            ("lpszClassName", wt.LPCWSTR),
            ("hIconSm", wt.HICON),
        ]


class RawInputLogger:
    """
    Windows Raw Input API を用いて、マウス移動(dx, dy)・クリック・主要キー入力を
    JSONLファイルへ非同期記録する軽量ロガー。時刻は互換用の t（エポックms）に加え、
    受信間隔診断用の t_us（エポックµs）も記録する。
    """

    def __init__(
        self,
        output_path: Optional[Path] = None,
        flush_interval_sec: float = 0.5,
        flush_batch_size: int = 256,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        ensure_data_dirs()
        if output_path is None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            output_path = RAW_LOG_DIR / f"raw_{ts}.jsonl"
        self.output_path = Path(output_path)
        self.flush_interval_sec = flush_interval_sec
        self.flush_batch_size = flush_batch_size
        self.on_event = on_event

        self._buffer: list[str] = []
        self._buffer_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._flush_thread: Optional[threading.Thread] = None
        self._win_thread_id: Optional[int] = None
        self._file_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._last_error: Optional[str] = None
        self._seq = 0
        self._event_count = 0
        self._start_epoch_ms: int = 0
        self._start_perf_ns: int = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def event_count(self) -> int:
        return self._event_count

    def _now_ms(self) -> int:
        """単調増加クロックに基づく高精度エポックミリ秒を返す。"""
        elapsed_ms = (time.perf_counter_ns() - self._start_perf_ns) // 1_000_000
        return self._start_epoch_ms + elapsed_ms

    def _now_pair(self) -> tuple[int, int]:
        """(エポックms, エポックµs) を同じ単調クロック読み取りから返す。"""
        elapsed_us = (time.perf_counter_ns() - self._start_perf_ns) // 1_000
        epoch_us = self._start_epoch_ms * 1_000 + elapsed_us
        return epoch_us // 1_000, epoch_us

    def _append_record(self, record: dict[str, Any]) -> None:
        with self._buffer_lock:
            self._seq += 1
            rec_with_seq = {**record, "seq": self._seq}
            self._buffer.append(json.dumps(rec_with_seq, separators=(",", ":")))
            self._event_count += 1
            should_flush = len(self._buffer) >= self.flush_batch_size
        if self.on_event:
            try:
                self.on_event(rec_with_seq)
            except Exception:
                pass
        if should_flush:
            self._flush_buffer()

    def _flush_buffer(self) -> None:
        # _file_lock を外側に固定し、バッチ抜出順＝ファイル追記順を厳密に保証する
        with self._file_lock:
            with self._buffer_lock:
                if not self._buffer:
                    return
                lines = self._buffer
                self._buffer = []
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

    def _flush_loop(self) -> None:
        while self._running:
            time.sleep(self.flush_interval_sec)
            self._flush_buffer()
        self._flush_buffer()

    def start(self) -> None:
        """バックグラウンドスレッドでRaw Inputメッセージループを開始する。"""
        if sys.platform != "win32":
            raise RuntimeError("RawInputLogger は Windows 環境専用です。")
        if self._running:
            return

        self._start_epoch_ms = int(time.time() * 1000)
        self._start_perf_ns = time.perf_counter_ns()
        self._last_error = None
        self._ready_event.clear()
        self._running = True

        self._thread = threading.Thread(
            target=self._run_message_loop, name="RawInputLoop", daemon=True
        )
        self._thread.start()

        if not self._ready_event.wait(timeout=3.0) or self._last_error is not None:
            self._running = False
            raise RuntimeError(self._last_error or "RawInputLogger の初期化がタイムアウトしました。")

        self._flush_thread = threading.Thread(
            target=self._flush_loop, name="RawInputFlush", daemon=True
        )
        self._flush_thread.start()

    def stop(self) -> Path:
        """メッセージループを停止し、残バッファを書き出して出力ファイルパスを返す。"""
        if not self._running:
            return self.output_path
        self._running = False
        if self._win_thread_id:
            ctypes.windll.user32.PostThreadMessageW(
                self._win_thread_id, WM_QUIT, 0, 0
            )
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._flush_thread and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=2.0)
        self._flush_buffer()
        return self.output_path

    def _run_message_loop(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._win_thread_id = kernel32.GetCurrentThreadId()

        # 64bit Windows 向けに全 Win32 API の引数・戻り値型を厳密に明示
        kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wt.HMODULE

        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.DefWindowProcW.restype = ctypes.c_ssize_t

        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wt.ATOM

        user32.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
        ]
        user32.CreateWindowExW.restype = wt.HWND

        user32.RegisterRawInputDevices.argtypes = [
            ctypes.POINTER(RAWINPUTDEVICE), wt.UINT, wt.UINT
        ]
        user32.RegisterRawInputDevices.restype = wt.BOOL

        user32.GetRawInputData.argtypes = [
            wt.HANDLE, wt.UINT, wt.LPVOID, ctypes.POINTER(wt.UINT), wt.UINT
        ]
        user32.GetRawInputData.restype = wt.UINT

        user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
        user32.GetMessageW.restype = wt.BOOL

        user32.DestroyWindow.argtypes = [wt.HWND]
        user32.DestroyWindow.restype = wt.BOOL

        user32.UnregisterClassW.argtypes = [wt.LPCWSTR, wt.HINSTANCE]
        user32.UnregisterClassW.restype = wt.BOOL

        def wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_INPUT:
                self._handle_wm_input(lparam)
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        # ガベージコレクション防止のためローカル参照を保持
        wnd_proc_cb = WNDPROC(wnd_proc)
        hinstance = kernel32.GetModuleHandleW(None)
        class_name = f"AimAnalyzerRawInput_{self._win_thread_id}"

        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = wnd_proc_cb
        wc.hInstance = hinstance
        wc.lpszClassName = class_name

        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._last_error = "RegisterClassExW に失敗しました。"
            self._running = False
            self._ready_event.set()
            return

        # フルスクリーン/ボーダレスゲーム中も確実に WM_INPUT を受け取るため非表示トップレベルウィンドウを使用
        WS_POPUP = 0x80000000
        hwnd = user32.CreateWindowExW(
            0, class_name, "AimAnalyzerRawSink", WS_POPUP, 0, 0, 0, 0,
            None, None, hinstance, None,
        )
        if not hwnd:
            user32.UnregisterClassW(class_name, hinstance)
            self._last_error = "CreateWindowExW に失敗しました。"
            self._running = False
            self._ready_event.set()
            return

        # マウス (UsagePage=1, Usage=2) & キーボード (UsagePage=1, Usage=6) を登録
        devices = (RAWINPUTDEVICE * 2)(
            RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd),
            RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, hwnd),
        )
        ok_reg = user32.RegisterRawInputDevices(
            devices, 2, ctypes.sizeof(RAWINPUTDEVICE)
        )
        if not ok_reg:
            user32.DestroyWindow(hwnd)
            user32.UnregisterClassW(class_name, hinstance)
            self._last_error = "RegisterRawInputDevices に失敗しました。"
            self._running = False
            self._ready_event.set()
            return

        self._ready_event.set()

        msg = wt.MSG()
        try:
            while self._running:
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret == -1:
                    self._last_error = "GetMessageW がエラー (-1) を返しました。"
                    break
                if ret == 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self._running = False
            user32.DestroyWindow(hwnd)
            user32.UnregisterClassW(class_name, hinstance)

    def _handle_wm_input(self, lparam: int) -> None:
        user32 = ctypes.windll.user32
        size = wt.UINT(0)
        header_size = ctypes.sizeof(RAWINPUTHEADER)
        h_raw = ctypes.c_void_p(lparam)
        user32.GetRawInputData(
            h_raw, RID_INPUT, None, ctypes.byref(size), header_size
        )
        if size.value == 0:
            return

        buf = ctypes.create_string_buffer(size.value)
        copied = user32.GetRawInputData(
            h_raw, RID_INPUT, buf, ctypes.byref(size), header_size
        )
        if copied != size.value:
            return

        raw = ctypes.cast(buf, ctypes.POINTER(RAWINPUT)).contents
        ts, ts_us = self._now_pair()

        if raw.header.dwType == RIM_TYPEMOUSE:
            mouse = raw.data.mouse
            dx = int(mouse.lLastX)
            dy = int(mouse.lLastY)
            bflags = int(mouse.buttons.usButtonFlags)

            if dx != 0 or dy != 0:
                self._append_record({"t": ts, "t_us": ts_us, "type": "move", "dx": dx, "dy": dy})

            if bflags & RI_MOUSE_LEFT_BUTTON_DOWN:
                self._append_record({"t": ts, "t_us": ts_us, "type": "click", "btn": "left", "state": "down"})
            if bflags & RI_MOUSE_LEFT_BUTTON_UP:
                self._append_record({"t": ts, "t_us": ts_us, "type": "click", "btn": "left", "state": "up"})
            if bflags & RI_MOUSE_RIGHT_BUTTON_DOWN:
                self._append_record({"t": ts, "t_us": ts_us, "type": "click", "btn": "right", "state": "down"})
            if bflags & RI_MOUSE_RIGHT_BUTTON_UP:
                self._append_record({"t": ts, "t_us": ts_us, "type": "click", "btn": "right", "state": "up"})

        elif raw.header.dwType == RIM_TYPEKEYBOARD:
            kb = raw.data.keyboard
            vk = int(kb.VKey)
            key_name = TRACKED_VIRTUAL_KEYS.get(vk)
            if key_name:
                state = "up" if (kb.Flags & RI_KEY_BREAK) else "down"
                self._append_record({"t": ts, "t_us": ts_us, "type": "key", "key": key_name, "state": state})


__all__ = [
    "RawInputLogger",
    "load_raw_jsonl",
    "compress_old_raw_logs",
]
