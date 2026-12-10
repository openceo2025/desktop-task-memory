"""R10's desktop workspace, backed exclusively by the controller contract.

The UI never captures input or issues desktop actions itself. Controller commands
run outside Tk's event loop; the visual overlay is a click-through native window.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import threading
import time
import tkinter as tk
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from .brand import APP_NAME

from tkinter import messagebox, simpledialog, ttk
from typing import Any, Callable

try:
    from PIL import Image, ImageTk
except ImportError:  # Tk can still display PNG evidence without Pillow.
    Image = ImageTk = None


COLORS = {
    "bg": "#101720", "panel": "#19232e", "card": "#202d3a",
    "line": "#334454", "text": "#e7edf4", "muted": "#9bafc2",
    "accent": "#73e1c2", "blue": "#65b5ff", "red": "#ff7c88",
    "yellow": "#ebcb86", "black": "#111d26", "warn_bg": "#3a3222",
}
FONT = "Yu Gothic UI" if os.name == "nt" else "DejaVu Sans"
MODE_LABELS = {
    "rem": ("REM練習中", "blue"), "rem_feedback": ("REM・訂正待ち", "yellow"),
    "organizing": ("整理中", "blue"), "recording_finished": ("記録終了", "muted"),
    "observing": ("記録中", "accent"), "off": ("完全オフ", "muted"),
    "running": ("実行中", "blue"), "awaiting_approval": ("承認待ち", "yellow"),
    "paused": ("停止中", "yellow"), "stopped": ("停止中", "yellow"),
    "error": ("確認が必要", "red"),
    "suspended": ("一時停止", "yellow"),
}
PRIMITIVE_LABELS = {
    "move": "移動", "mouse_move": "移動", "click": "クリック",
    "left_click": "左クリック", "right_click": "右クリック", "click_left": "左クリック",
    "middle_click": "中央クリック", "click_right": "右クリック", "click_middle": "中央クリック", "double_click": "ダブルクリック",
    "mouse_down": "ボタンを押す", "mouse_up": "ボタンを離す",
    "drag": "ドラッグ", "scroll": "スクロール", "wheel": "スクロール",
    "key": "キー入力", "key_press": "キー入力", "key_down": "キーを押す",
    "key_up": "キーを離す", "hotkey": "同時押し", "key_chord": "同時押し", "type": "文字入力",
    "text": "文字入力", "type_text": "文字入力", "wait": "待機",
}
EVENT_LABELS = {"observed": "観察", "action_result": "実行結果", "need_help": "確認待ち",
                "error": "エラー", "finished": "完了", "stopped": "停止", "feedback": "評価",
                "dream": "記憶の整理", "matched": "期待どおり", "mismatch": "画面が不一致",
                "unverified": "結果未確認", "completed": "完了", "executed_unverified": "実行済み・未確認"}


EVENT_LABELS.update(recording_boundary='記録の区切り',recording_gap='記録の欠落',recording_error='記録の失敗',entry_unresolved='入口が未確定')
EVENT_LABELS.update(business_finished='業務の結果',business_stage='業務の手順')
EVENT_LABELS.update(speech_screen='声と画面')
REASON_LABELS={'own_window':'アプリの画面操作','explicit_reset':'記録のリセット','execution_requested':'実行開始',
               'execution_finished':'実行終了','stale_before_frame':'前の画像が古い','missing_before_frame':'前の画像がない',
               'before_frame_missing_or_stale':'前の画像がないか古い','input_processing_failed':'入力記録に失敗',
               'target_outside_capture':'対象が撮影範囲外','off':'観察オフ','uncertain':'候補を確定できない'}


def item_label(item: dict[str, Any]) -> str:
    """Use actual labels, with a readable primitive fallback for new nodes."""
    label = item.get("label") or item.get("name")
    if label:
        return str(label)
    primitive = item.get("primitive") or item.get("kind") or "操作"
    if isinstance(primitive, dict):
        primitive = primitive.get("kind") or primitive.get("type") or "操作"
    primitive = getattr(primitive, "value", primitive)
    return PRIMITIVE_LABELS.get(str(primitive), EVENT_LABELS.get(str(primitive), str(primitive)))


def edge_endpoints(edge: dict[str, Any]) -> tuple[str, str]:
    return (str(edge.get("source") or edge.get("source_id") or ""),
            str(edge.get("target") or edge.get("target_id") or ""))


def probability(value: Any) -> float:
    try:
        number = float(value)
        return min(1.0, max(0.0, number)) if math.isfinite(number) else 0.0
    except (ValueError, TypeError):
        return 0.0


def probability_label(value: Any) -> str:
    try:
        return f"{probability(value):.1%}" if value is not None and math.isfinite(float(value)) else "未取得"
    except (ValueError, TypeError):
        return "未取得"


def display_time(value: Any) -> str:
    text = str(value or "")
    if "T" in text:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone(timedelta(hours=9))).strftime("%H:%M:%S")
        except ValueError:
            pass
    return text[:8]


def graph_positions(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Stable bounded breadth-first layout, including cycles and isolated nodes."""
    ids = list(dict.fromkeys(str(n["id"]) for n in nodes if n.get("id")))
    known = set(ids)
    children: dict[str, list[str]] = defaultdict(list)
    incoming = {node_id: 0 for node_id in ids}
    for edge in edges:
        source, target = edge_endpoints(edge)
        if source in known and target in known:
            children[source].append(target)
            incoming[target] += 1
    ranks: dict[str, int] = {}
    roots = [node_id for node_id in ids if not incoming[node_id]]
    for root in roots + ids:
        if root in ranks:
            continue
        ranks[root] = 0
        pending = deque([root])
        while pending:
            current = pending.popleft()
            for child in children[current]:
                if child not in ranks:
                    ranks[child] = min(ranks[current] + 1, 10)
                    pending.append(child)
    rows: dict[int, int] = defaultdict(int)
    result = {}
    for node_id in ids:
        rank = ranks[node_id]
        result[node_id] = (105.0 + rank * 190.0, 75.0 + rows[rank] * 105.0)
        rows[rank] += 1
    return result


class CommandQueue:
    """Serialize ordinary mutations and let stop requests bypass a busy command."""

    def __init__(self, controller: Any):
        self.controller = controller
        self.commands: queue.Queue[tuple[str, tuple[Any, ...], dict[str, Any], int] | None] = queue.Queue()
        self.results: queue.Queue[tuple[str, Any, Exception | None]] = queue.Queue()
        self.closed = False
        self.generation = 0
        self.urgent_command: tuple[str, tuple[Any, ...], dict[str, Any], int] | None = None
        self.worker = threading.Thread(target=self._work, name="r10-ui-commands", daemon=True)
        self.worker.start()

    def submit(self, method: str, *args: Any, urgent: bool = False, **kwargs: Any) -> None:
        if self.closed:
            return
        if urgent:
            self.generation += 1
            command = (method, args, kwargs, self.generation)
            self.urgent_command = command
            threading.Thread(target=self._execute, args=(command,), daemon=True,
                             name="r10-ui-stop").start()
        else:
            command = (method, args, kwargs, self.generation)
            self.commands.put(command)

    def _execute(self, command: tuple[str, tuple[Any, ...], dict[str, Any], int]) -> None:
        method, args, kwargs, generation = command
        if generation != self.generation or self.closed:
            return
        try:
            result = getattr(self.controller, method)(*args, **kwargs)
            self.results.put((method, result, None))
        except Exception as exc:
            self.results.put((method, None, exc))
        finally:
            # A slow start must not undo a stop that arrived while it was running.
            if generation != self.generation and self.urgent_command and not self.closed:
                self._execute(self.urgent_command)

    def _work(self) -> None:
        while True:
            command = self.commands.get()
            if command is None:
                return
            if not self.closed:
                self._execute(command)

    def close(self) -> None:
        self.closed = True
        self.commands.put(None)


class AttentionOverlay:
    """Windows-only click-through visual evidence of observation and targeting."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.window: tk.Toplevel | None = None
        self.canvas: tk.Canvas | None = None
        self.last: tuple[Any, ...] | None = None
        self._animation: str | None = None
        self._display_rect: tuple[float, ...] | None = None

    def update(self, enabled: bool, focus: Any, target: Any) -> None:
        if os.name != "nt" or not enabled:
            self.hide()
            return
        width, height = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        rect = tuple(focus) if isinstance(focus, (list, tuple)) and len(focus) == 4 else (2, 2, width - 4, height - 4)
        point = tuple(target) if isinstance(target, (list, tuple)) and len(target) == 2 else None
        key = (rect, point, width, height)
        if self.window and self.last == key and self.window.state() != "withdrawn":
            return
        if self.window is None:
            window = tk.Toplevel(self.root)
            window.withdraw()
            window.attributes('-toolwindow',True)
            window.overrideredirect(True)
            window.configure(bg="#010203")
            window.attributes("-topmost", True)
            window.attributes("-transparentcolor", "#010203")
            self.canvas = tk.Canvas(window, bg="#010203", highlightthickness=0, bd=0)
            self.canvas.pack(fill="both", expand=True)
            self.window = window
            window.update_idletasks()
            user32 = ctypes.windll.user32
            user32.GetParent.argtypes = [ctypes.c_void_p]
            user32.GetParent.restype = ctypes.c_void_p
            hwnd = user32.GetParent(window.winfo_id()) or window.winfo_id()
            get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_style.restype = ctypes.c_ssize_t
            set_style.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            set_style.restype = ctypes.c_ssize_t
            # TRANSPARENT | LAYERED | TOOLWINDOW | NOACTIVATE
            set_style(hwnd, -20, (get_style(hwnd, -20) | 0x20 | 0x80000 | 0x80 | 0x08000000) & ~0x40000)
            # Own overlay must not become part of the pixels used to locate a target.
            user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p,ctypes.c_uint]
            user32.SetWindowDisplayAffinity(hwnd,0x11)
        self.window.geometry(f"{width}x{height}+0+0")
        self.window.deiconify() if self.window.state()=='withdrawn' else None
        self.window.attributes('-alpha',1.)
        self.last = key
        self._cancel_animation()
        start = self._display_rect or (2, 2, width - 4, height - 4)
        if start == rect:
            self._draw(rect, point)
            return
        started = time.monotonic()

        def animate() -> None:
            self._animation = None
            if self.window is None or self.last != key:
                return
            progress = min(1.0, (time.monotonic() - started) / 0.55)
            eased = progress * progress * (3 - 2 * progress)
            current = tuple(a + (b - a) * eased for a, b in zip(start, rect))
            self._draw(current, point)
            if progress < 1:
                self._animation = self.root.after(16, animate)

        # A short transition makes the resolved focus visible. Intermediate
        # rectangles are a display animation, not claims about model reasoning.
        animate()

    def _draw(self, rect: tuple[float, ...], point: tuple[float, ...] | None) -> None:
        if self.canvas is None:
            return
        self._display_rect = rect
        self.canvas.delete("all")
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, outline=COLORS["blue"], width=3)
        if point:
            x, y = point
            self.canvas.create_oval(x - 18, y - 18, x + 18, y + 18, outline=COLORS["red"], width=3)
            self.canvas.create_line(x - 26, y, x + 26, y, fill=COLORS["red"], width=2)
            self.canvas.create_line(x, y - 26, x, y + 26, fill=COLORS["red"], width=2)

    def _cancel_animation(self) -> None:
        if self._animation:
            self.root.after_cancel(self._animation)
            self._animation = None

    def hide(self) -> None:
        self._cancel_animation()
        if self.window is not None:
            self.window.attributes('-alpha',0.)
        self.last = None
        self._display_rect = None

    def close(self) -> None:
        self.hide()
        if self.window is not None:
            self.window.destroy()
            self.window = None


class App:
    def __init__(self, controller: Any, root: tk.Tk | None = None):
        self.controller = controller
        self.root = root or tk.Tk()
        self.root.title(APP_NAME)
        self.root.configure(bg=COLORS["bg"])
        # × only puts the window away; R10 keeps running and says so.
        self.root.protocol("WM_DELETE_WINDOW", self._hide_window)
        data_dir = getattr(controller, "data_dir", None)
        self._view_prefs_path = Path(data_dir) / "ui-view.json" if data_dir else None
        self._view_prefs = self._load_view_prefs()
        self._home: dict[str, Any] = {}
        self._details_shown = False
        self.commands = CommandQueue(controller)
        from .ui_snapshot import SnapshotWorker
        self.snapshot_worker=SnapshotWorker(getattr(controller,'display_snapshot',controller.snapshot))
        self._last_live_state=None
        self._last_render_second=None
        self.overlay = AttentionOverlay(self.root)
        from .pet_adapter import PetAdapter
        self.execution_overlay=PetAdapter(self.root,self._stop,self._approve,self._show_recording_workspace,
            pause=lambda:self._command('pause_execution'),resume=lambda:self._command('resume_execution'),
            correct=lambda step_id:self._command('correct_execution_step',step_id,urgent=True),
            request=lambda text:self._command('message',text) if self.controller.rem_active or self.controller.running else self._desktop_request('request',text),quit_app=self._request_quit,
            point=self._point_rem,recording_menu=self._pet_recording_menu,
            prefs_path=self.controller.data_dir/'pet-view.json')
        self.execution_overlay.choose_memory=lambda identity,action:self._command('choose_memory',identity,action,urgent=True)
        self.snapshot: dict[str, Any] = {}
        self.selected_node: str | None = None
        self.selected_candidate: str | None = None
        self.selected_evidence: str | None = None
        self.variables: dict[str, Any] = {}
        self._dialog_results: dict[str, tuple[tk.Toplevel, ttk.Button, tk.StringVar]] = {}
        self.closed = False
        self._updating = False
        self._recording_pending=False
        self._signatures: dict[str, str] = {}
        self._images: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._timeline_photos: list[Any] = []
        self._preview_photo: Any = None
        self._own_region_timer: str | None = None
        self._preview_timer: str | None = None
        self._approval_timer: str | None = None
        self._announced_approval: str | None = None
        self._request_timer: str | None = None
        self._graph_scale = 0.9
        self.observing = tk.BooleanVar(value=True)
        self.approval_mode = tk.BooleanVar(value=True)
        self.microphone = tk.BooleanVar(value=False)
        self.remote_input=tk.BooleanVar(value=False)
        self.record_on_start=tk.BooleanVar(value=bool(controller.preferences.get('record_on_start',False)))
        self.show_overlay = tk.BooleanVar(value=True)
        self.node_approval = tk.BooleanVar(value=False)
        self._styles()
        self._build()
        self._set_details(bool(self._view_prefs.get("details", False)), save=False)
        self.root.bind("<Control-Return>", lambda event: self._request())
        self.root.bind("<Configure>", self._schedule_own_region, add="+")
        self.root.bind("<Unmap>", self._unmapped, add="+")
        self.root.bind("<Map>", self._mapped, add="+")
        self.root.after(100, self._register_window)
        self.root.after(150, self._poll)
        self.controller.presentation.attached=True
        self.root.after(25,self._poll_presentation)

    def _styles(self) -> None:
        self.root.option_add("*Font", (FONT, 10))
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=COLORS["panel"])
        style.configure("TLabel", background=COLORS["panel"], foreground=COLORS["text"])
        style.configure("TButton", background=COLORS["card"], foreground=COLORS["text"],
                        bordercolor=COLORS["line"], lightcolor=COLORS["line"], darkcolor=COLORS["line"], padding=(10, 7), focusthickness=1)
        style.map("TButton", background=[("active", COLORS["line"])],
                  foreground=[("disabled", "#6e7d8b")])
        style.configure("Accent.TButton", background=COLORS["accent"], foreground=COLORS["black"])
        style.map("Accent.TButton", background=[("disabled", COLORS["card"]), ("active", "#a3ecd7")],
                  foreground=[("disabled", COLORS["muted"]), ("!disabled", COLORS["black"])])
        style.configure("Primary.TButton", background=COLORS["accent"], foreground=COLORS["black"],
                        font=(FONT, 13, "bold"), padding=(24, 10))
        style.map("Primary.TButton", background=[("disabled", COLORS["card"]), ("active", "#a3ecd7")],
                  foreground=[("disabled", COLORS["muted"]), ("!disabled", COLORS["black"])])
        style.configure("Danger.TButton", background="#713e48", foreground="#fff1f3")
        style.map("Danger.TButton", background=[("active", "#975463")])
        style.configure("TCheckbutton", background=COLORS["panel"], foreground=COLORS["text"], padding=3)
        style.map("TCheckbutton", background=[("active", COLORS["panel"])])
        style.configure("TEntry", fieldbackground=COLORS["bg"], foreground=COLORS["text"],
                        bordercolor=COLORS["line"], padding=7, insertcolor=COLORS["text"])
        style.configure("TCombobox", fieldbackground=COLORS["bg"], foreground=COLORS["text"],
                        background=COLORS["card"], bordercolor=COLORS["line"], padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", COLORS["bg"])], foreground=[("readonly", COLORS["text"])])
        self.root.option_add("*TCombobox*Listbox.background", COLORS["card"])
        self.root.option_add("*TCombobox*Listbox.foreground", COLORS["text"])
        style.configure("TNotebook", background=COLORS["panel"], bordercolor=COLORS["line"], lightcolor=COLORS["line"], darkcolor=COLORS["line"], borderwidth=0)
        style.configure("TNotebook.Tab", background=COLORS["panel"], foreground=COLORS["muted"], bordercolor=COLORS["line"], lightcolor=COLORS["line"], darkcolor=COLORS["line"], padding=(15, 9))
        style.map("TNotebook.Tab", background=[("selected", COLORS["card"])],
                  foreground=[("selected", COLORS["accent"])])
        style.configure("Treeview", background=COLORS["bg"], fieldbackground=COLORS["bg"],
                        foreground=COLORS["text"], rowheight=30, borderwidth=0)
        style.configure("Treeview.Heading", background=COLORS["card"], foreground=COLORS["muted"], relief="flat")
        style.map("Treeview", background=[("selected", "#355b6a")])
        style.configure("Vertical.TScrollbar", background=COLORS["line"], troughcolor=COLORS["bg"], borderwidth=0)
        style.configure("Horizontal.TScrollbar", background=COLORS["line"], troughcolor=COLORS["bg"], borderwidth=0)

    @staticmethod
    def _label(parent: tk.Misc, text: str, *, muted: bool = False, size: int = 10,
               bold: bool = False, **kwargs: Any) -> tk.Label:
        return tk.Label(parent, text=text, bg=parent.cget("bg"),
                        fg=COLORS["muted" if muted else "text"],
                        font=(FONT, size, "bold" if bold else "normal"), **kwargs)

    @staticmethod
    def _panel(parent: tk.Misc, **kwargs: Any) -> tk.Frame:
        return tk.Frame(parent, bg=COLORS["panel"], **kwargs)

    def _scroll_panel(self, parent: tk.Frame) -> tk.Frame:
        canvas = tk.Canvas(parent, bg=COLORS["panel"], highlightthickness=0, width=260, height=350)
        scroll = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        body = self._panel(canvas)
        window = canvas.create_window((0, 0), window=body, anchor="nw")

        def resized(event: tk.Event | None = None) -> None:
            if body.winfo_width()!=canvas.winfo_width():
                # A later label/text size request can enlarge the embedded
                # frame without a canvas resize event. Reapply its fixed width.
                canvas.itemconfigure(window,width=0)
                canvas.itemconfigure(window,width=canvas.winfo_width())
            canvas.configure(scrollregion=canvas.bbox("all"))
            if body.winfo_reqheight() > canvas.winfo_height() + 2:
                if not scroll.winfo_ismapped():
                    scroll.pack(side="right", fill="y")
            elif scroll.winfo_ismapped():
                scroll.pack_forget()

        body.bind("<Configure>", resized)
        canvas.bind("<Configure>", lambda event: (canvas.itemconfigure(window, width=event.width), resized()))
        return body

    @staticmethod
    def _text(parent: tk.Misc, **kwargs: Any) -> tk.Text:
        return tk.Text(parent, bg=COLORS["bg"], fg=COLORS["text"], insertbackground=COLORS["accent"],
                       selectbackground="#355b6a", relief="flat", borderwidth=0,
                       highlightthickness=1, highlightbackground=COLORS["line"],
                       highlightcolor=COLORS["accent"], padx=10, pady=9,
                       wrap="word", font=(FONT, 10), **kwargs)

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=COLORS["bg"], padx=20, pady=10)
        header.pack(fill="x")
        self._label(header, APP_NAME, size=22, bold=True).pack(side="left", anchor="n")
        self.readiness_label=tk.Label(header,text='モデルを準備しています…',anchor='w',justify='left',
            bg=COLORS['bg'],fg=COLORS['yellow'],padx=16,pady=3,wraplength=520,font=(FONT,9))
        self.readiness_label.pack(side='left',anchor='n')
        self.count_label = self._label(header, "記憶 0  ·  接続 0", muted=True, size=9,
                                       justify="right", wraplength=430)
        self.count_label.pack(side="right", anchor="n")
        self._build_home()
        self.footer = tk.Frame(self.root, bg=COLORS["bg"])
        self.footer.pack(side="bottom", fill="x", padx=20, pady=(6, 9))
        self.notice = self._label(self.footer, "", muted=True, anchor="w", justify="left", wraplength=430)
        self.notice.pack(side="left", fill="x", expand=True)
        ttk.Button(self.footer, text="アプリを終了", command=self._request_quit).pack(side="right")
        self.details_button = ttk.Button(self.footer, text="詳しい操作 ▾", command=self._toggle_details)
        self.details_button.pack(side="right", padx=6)
        ttk.Button(self.footer, text="使い方", command=self._help).pack(side="right")
        self._build_details()

    def _build_home(self) -> None:
        """The always-visible card: one state, the next button and its helpers."""
        home = self._panel(self.root, padx=18, pady=12)
        home.pack(fill="x", padx=16)
        self.home = home
        top = self._panel(home)
        top.pack(fill="x")
        self.home_dot = tk.Canvas(top, width=20, height=20, bg=COLORS["panel"], highlightthickness=0)
        self.home_dot.pack(side="left", padx=(0, 8))
        self.home_title = self._label(top, "接続中", size=18, bold=True)
        self.home_title.pack(side="left")
        self.home_detail = self._label(home, "", muted=True, justify="left", anchor="w", wraplength=700)
        self.home_detail.pack(fill="x", pady=(6, 0))
        self.home_warning = tk.Label(home, text="", anchor="w", justify="left", bg=COLORS["warn_bg"],
                                     fg=COLORS["yellow"], padx=10, pady=6, wraplength=680, font=(FONT, 10))
        self.home_buttons = self._panel(home)
        self.home_buttons.pack(fill="x", pady=(10, 0))
        self.primary_button = ttk.Button(self.home_buttons, text="記録を開始", style="Primary.TButton",
                                         command=self._primary_action)
        self.primary_button.pack(side="left")
        # The company checklist calls this button by its label; keep the old name too.
        self.recording_button = self.primary_button
        self.secondary_frame = self._panel(self.home_buttons)
        self.secondary_frame.pack(side="left", padx=(10, 0))
        self.status_label = tk.Label(home, text="日常の操作を観察する準備をしています。", anchor="w", justify="left",
                                     bg=COLORS["panel"], fg=COLORS["muted"], wraplength=700, font=(FONT, 9))
        self.status_label.pack(fill="x", pady=(10, 0))
        self.execution_label=tk.Label(home,text='',anchor='w',justify='left',
            bg=COLORS['card'],fg=COLORS['yellow'],padx=14,pady=9,wraplength=680)
        self.organization_holder = tk.Frame(home, bg=COLORS['panel'])
        self.organization_holder.pack(fill='x')
        self.organization_card = tk.Frame(self.organization_holder, bg=COLORS['card'], padx=14, pady=10)
        self.organization_title = self._label(self.organization_card, '', size=12, bold=True)
        self.organization_title.pack(anchor='w')
        self.organization_detail = self._label(self.organization_card, '', wraplength=660, justify='left')
        self.organization_detail.pack(anchor='w', pady=4)
        self.organization_elapsed = self._label(self.organization_card, '', muted=True)
        self.organization_elapsed.pack(anchor='w')
        self.organization_bar = ttk.Progressbar(self.organization_card, mode='indeterminate')
        self._organization_animating = False

    # The details keep at least this height; a shorter window scrolls them
    # instead of squeezing the panels until their buttons disappear.
    DETAILS_MIN_HEIGHT = 660

    def _scrolling_details(self) -> tk.Frame:
        """The details as one vertically scrolling page inside ``self.details``."""
        canvas = tk.Canvas(self.details, bg=COLORS["bg"], highlightthickness=0)
        scroll = ttk.Scrollbar(self.details, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg=COLORS["bg"])
        window = canvas.create_window((0, 0), window=body, anchor="nw")

        def fit(event: tk.Event | None = None) -> None:
            width, height = canvas.winfo_width(), max(canvas.winfo_height(), self.DETAILS_MIN_HEIGHT)
            canvas.itemconfigure(window, width=width, height=height)
            canvas.configure(scrollregion=(0, 0, width, height))
            needed = canvas.winfo_height() < self.DETAILS_MIN_HEIGHT
            if needed and not scroll.winfo_ismapped():
                scroll.pack(side="right", fill="y", before=canvas)
            elif not needed and scroll.winfo_ismapped():
                scroll.pack_forget()
                canvas.yview_moveto(0)

        def wheel(event: tk.Event) -> None:
            widget = event.widget
            if (not isinstance(widget, tk.Misc) or not str(widget).startswith(str(self.details))
                    or not scroll.winfo_ismapped()):
                return
            # Lists, texts and other canvases scroll themselves.
            if isinstance(widget, (tk.Text, tk.Listbox, ttk.Treeview)) or (isinstance(widget, tk.Canvas) and widget is not canvas):
                return
            canvas.yview_scroll(-int(event.delta / 120) or (-1 if event.delta > 0 else 1), "units")

        canvas.bind("<Configure>", fit)
        self.root.bind_all("<MouseWheel>", wheel, add="+")
        self.details_canvas = canvas
        return body

    def _build_details(self) -> None:
        """Everything that is not part of the daily record → save → organize flow."""
        self.details = tk.Frame(self.root, bg=COLORS["bg"])
        page = self._scrolling_details()
        controls = self._panel(page, padx=14, pady=7)
        controls.pack(fill="x", padx=16, pady=(8, 0))
        self.mode_badge = self._label(controls, "接続中", bold=True)
        self.mode_badge.pack(side="left", padx=(0, 12))
        ttk.Button(controls,text='完全オフ',command=self._off).pack(side='left')
        ttk.Button(controls, text="接続状態", command=self._connection_details).pack(side="left", padx=8)
        settings=self._panel(page,padx=14,pady=5)
        settings.pack(fill='x',padx=16)
        self._label(settings,'設定',muted=True).pack(side='left',padx=(0,12))
        ttk.Checkbutton(settings,text='起動時に記録する',variable=self.record_on_start,
            command=lambda:self._command('set_record_on_start',self.record_on_start.get())).pack(side='left',padx=8)
        ttk.Checkbutton(settings,text='リモート操作を記録',variable=self.remote_input,
            command=lambda:self._command('set_remote_input',self.remote_input.get())).pack(side='left',padx=8)
        ttk.Checkbutton(settings, text="操作ごとに承認を求める", variable=self.approval_mode,
                        command=lambda: self._command("set_approval", self.approval_mode.get())).pack(side="left", padx=8)
        ttk.Checkbutton(settings, text="音声を聞く", variable=self.microphone,
                        command=lambda: self._command("set_microphone", self.microphone.get())).pack(side="left", padx=8)
        ttk.Checkbutton(settings, text="視線表示", variable=self.show_overlay,
                        command=self._update_overlay).pack(side="left", padx=8)
        self.recording_label=tk.Label(page,text='',anchor='w',bg=COLORS['bg'],fg=COLORS['accent'],padx=20,pady=6,wraplength=1100,justify='left')
        self.recording_label.pack(fill='x')

        main = tk.PanedWindow(page, orient="horizontal", bg=COLORS["bg"],
                              sashwidth=7, bd=0, opaqueresize=True)
        left = self._panel(main, padx=14, pady=12)
        center = self._panel(main, padx=8, pady=8)
        right = self._panel(main, padx=14, pady=12)
        main.add(left, minsize=255, width=300, stretch="never")
        main.add(center, minsize=390, width=760, stretch="always")
        main.add(right, minsize=240, width=300, stretch="never")
        self._build_left(self._scroll_panel(left))
        self._build_center(center)
        self._build_right(self._scroll_panel(right))
        self._build_timeline(page)
        main.pack(fill="both", expand=True, padx=16)

    def _build_left(self, parent: tk.Frame) -> None:
        self._label(parent, "一緒に進める", size=13, bold=True).pack(anchor="w")
        self._label(parent, "普段どおり操作すると、記憶がつながります。", muted=True,
                    wraplength=265, justify="left").pack(fill="x", pady=(6, 12))
        self.goal_input = self._text(parent, height=3)
        self.goal_input.pack(fill="x")
        self.goal_input.insert("1.0", "")
        self._label(parent, "してほしいことを入力  ·  Ctrl + Enter", muted=True, size=9).pack(anchor="w", pady=4)
        run_row = tk.Frame(parent, bg=COLORS["panel"])
        run_row.pack(fill="x", pady=(2, 12))
        self.run_button = ttk.Button(run_row, text="依頼して開始", style="Accent.TButton", command=self._request)
        self.run_button.pack(side="left", fill="x", expand=True)
        self.variables_button = ttk.Button(run_row, text="変数", command=self._edit_variables)
        self.variables_button.pack(side="right", padx=(5, 0))
        self.goal_label = self._label(parent, "現在の目的はありません", muted=True, justify="left", wraplength=265, anchor="w")
        self.goal_label.pack(fill="x", pady=(0, 8))
        self.conversation = self._text(parent, height=5, state="disabled")
        self.conversation.pack(fill="both", expand=True)
        self.message_input = ttk.Entry(parent)
        self.message_input.pack(fill="x", pady=(8, 4))
        self.message_input.bind("<Return>", lambda event: self._send_message())
        ttk.Button(parent, text="助言・目的の変更を伝える", command=self._send_message).pack(fill="x")
        voice_row=tk.Frame(parent,bg=COLORS['panel'])
        voice_row.pack(fill='x',pady=(4,0))
        ttk.Button(voice_row,text='発話を確認・修正',command=self._review_utterance).pack(side='left',fill='x',expand=True)
        ttk.Button(voice_row,text='区切りを保存（記録は続行）',command=lambda:self._command('finish_demonstration')).pack(side='right')
        self.demonstration_label=self._label(parent,'説明は後からでも保存できます。記憶の整理で過去の画面と照合します。',muted=True,wraplength=265,justify='left')
        self.demonstration_label.pack(fill='x',pady=4)
        self._label(parent, "今の操作列に名前をつける", muted=True, size=9).pack(anchor="w", pady=(13, 5))
        task_row = tk.Frame(parent, bg=COLORS["panel"])
        task_row.pack(fill="x")
        self.task_name = ttk.Entry(task_row)
        self.task_name.pack(side="left", fill="x", expand=True)
        ttk.Button(task_row, text="覚える", command=self._mark_task).pack(side="right", padx=(5, 0))

    def _build_center(self, parent: tk.Frame) -> None:
        self.tabs = ttk.Notebook(parent)
        self.tabs.pack(fill="both", expand=True)
        live = self._panel(self.tabs, padx=12, pady=10)
        graph = self._panel(self.tabs, padx=10, pady=10)
        memory = self._panel(self.tabs, padx=12, pady=10)
        self.tabs.add(live, text="いま見ている画面")
        self.tabs.add(graph, text="手続きのグラフ")
        self.tabs.add(memory, text="記憶の整理")
        self.preview_title = self._label(live, "メインモニターの観察", bold=True)
        self.preview_title.pack(anchor="w", pady=(0, 7))
        self.preview = tk.Canvas(live, bg=COLORS["bg"], highlightthickness=0, height=1)
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Configure>", lambda event: self._schedule_preview())
        self.preview_caption = self._label(live, "画面が届くと、ここに表示します。", muted=True,
                                           wraplength=600, justify="left", anchor="w")
        self.preview_caption.pack(fill="x", pady=(8, 0))
        ttk.Button(live, text="最新の観察に戻る", command=self._return_live).pack(anchor="e", pady=(8, 0))
        graph_bar = tk.Frame(graph, bg=COLORS["panel"])
        graph_bar.pack(fill="x", pady=(0, 6))
        self.graph_caption = self._label(graph_bar, "操作がノードに、順序が矢印になります。", muted=True, size=9)
        self.graph_caption.pack(side="left")
        ttk.Button(graph_bar, text="＋", width=3, command=lambda: self._zoom_graph(1.2)).pack(side="right")
        ttk.Button(graph_bar, text="−", width=3, command=lambda: self._zoom_graph(1 / 1.2)).pack(side="right", padx=3)
        self.route_only=tk.BooleanVar(value=False)
        ttk.Checkbutton(graph_bar,text="今回の経路",variable=self.route_only,command=self._draw_graph).pack(side="right",padx=6)
        self.explanations_only=tk.BooleanVar(value=False)
        ttk.Checkbutton(graph_bar,text="説明のつながり",variable=self.explanations_only,command=self._draw_graph).pack(side="right",padx=6)
        self.route_caption=self._label(graph,"普段の操作から、依頼に使える経路と完了の目印を探します。",muted=True,size=9,wraplength=650,justify="left")
        self.route_caption.pack(fill="x",pady=(0,6))
        graph_holder = tk.Frame(graph, bg=COLORS["bg"])
        graph_holder.pack(fill="both", expand=True)
        self.graph = tk.Canvas(graph_holder, bg=COLORS["bg"], highlightthickness=0, height=1)
        self.graph.grid(row=0, column=0, sticky="nsew")
        graph_holder.rowconfigure(0, weight=1)
        graph_holder.columnconfigure(0, weight=1)
        x_scroll = ttk.Scrollbar(graph_holder, orient="horizontal", command=self.graph.xview)
        y_scroll = ttk.Scrollbar(graph_holder, orient="vertical", command=self.graph.yview)
        self.graph.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        x_scroll.grid(row=1, column=0, sticky="ew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.graph.bind("<ButtonPress-2>", lambda event: self.graph.scan_mark(event.x, event.y))
        self.graph.bind("<B2-Motion>", lambda event: self.graph.scan_dragto(event.x, event.y, gain=1))
        self._label(graph, "ノードを選択して承認フラグを編集。矢印は一方向です。", muted=True, size=9).pack(anchor="w", pady=(7, 0))
        self.node_tree = ttk.Treeview(graph, columns=("operation", "approval"), show="headings", height=3, selectmode="browse")
        self.node_tree.heading("operation", text="操作 / 作業の入口")
        self.node_tree.heading("approval", text="必ず承認")
        self.node_tree.column("operation", width=330)
        self.node_tree.column("approval", width=75, stretch=False, anchor="center")
        self.node_tree.pack(fill="x", pady=(8, 0))
        self.node_tree.bind("<<TreeviewSelect>>", self._tree_node_selected)
        edit_row = tk.Frame(graph, bg=COLORS["panel"])
        edit_row.pack(fill="x", pady=(7, 0))
        ttk.Button(edit_row, text="詳細編集", command=self._edit_node).pack(side="left")
        ttk.Button(edit_row, text="矢印をつなぐ", command=self._connect_nodes).pack(side="left", padx=5)
        ttk.Button(edit_row, text="文脈で分ける", command=self._split_node).pack(side="left")
        ttk.Button(edit_row, text="画面条件", command=self._remember_condition).pack(side="left",padx=5)
        ttk.Button(edit_row, text="リハーサル", command=self._rehearse).pack(side="right")
        self._label(memory, "眠っている間に、記憶を整える", size=13, bold=True).pack(anchor="w")
        self._label(memory, "後から話した説明を過去の画面・操作と照合し、証拠を残して記憶を整理します。\n画面を操作するリハーサルは、選んだノードから明示的に開始します。",
                    muted=True, justify="left", wraplength=580).pack(fill="x", pady=(8, 12))
        self.dream_button = ttk.Button(memory, text="全履歴から手順を整理", command=lambda: self._command("organize_recording"), style="Accent.TButton")
        self.dream_button.pack(anchor="w")
        self.dream_result = self._text(memory, height=5, state="disabled")
        self.dream_result.pack(fill="x", pady=12)
        rem_controls=tk.Frame(memory,bg=COLORS['panel'])
        rem_controls.pack(fill='x',pady=5)
        ttk.Button(rem_controls,text='REM練習を選ぶ（監視付き）',command=lambda:self._command('list_rem_tasks')).pack(side='left')
        ttk.Button(rem_controls,text='ここを教える',command=self._point_rem).pack(side='left',padx=8)
        ttk.Button(rem_controls,text='REM練習を終了',command=lambda:self._command('end_rem')).pack(side='left')
        storage=tk.Frame(memory,bg=COLORS['panel']);storage.pack(fill='x',pady=5)
        self._label(storage,'生記録は最大3日 / 保存容量上限（GB・空欄は未設定）',muted=True).pack(anchor='w',fill='x')
        self.storage_budget=tk.StringVar(value=str(self.controller.preferences.get('storage_budget_gb') or ''))
        ttk.Entry(storage,textvariable=self.storage_budget,width=7).pack(side='left',padx=5)
        ttk.Button(storage,text='設定',command=lambda:self._command('set_storage_budget',self.storage_budget.get())).pack(side='left')
        ttk.Button(storage,text='重複と保存容量を整理',command=lambda:self._command('compact_memory')).pack(side='left',padx=6)
        ttk.Button(storage,text='選択ノードの画像マスク',command=self._edit_visual_mask).pack(side='left',padx=6)
        self._set_text(self.dream_result, "整理の結果がここに表示されます。")
        self.business_label=self._label(memory,"業務の記憶: 普段の操作から自動で整理します。",muted=True,wraplength=580,justify='left')
        self.business_label.pack(fill='x',pady=(0,8))
        self.business_details=self._text(memory,height=6,state='disabled')
        self.business_details.pack(fill='x',pady=(0,8))
        ttk.Button(memory,text='整理した知識と元の記録を見る',
                   command=lambda:self._command('inspect_knowledge')).pack(anchor='w',pady=(0,8))
        self._label(memory, "一時保管された観察画像", bold=True).pack(anchor="w", pady=(2, 6))
        self.trash_tree = ttk.Treeview(memory, columns=("label", "reason"), show="headings", height=4, selectmode="browse")
        self.trash_tree.heading("label", text="記憶")
        self.trash_tree.heading("reason", text="状態")
        self.trash_tree.column("label", width=310)
        self.trash_tree.column("reason", width=160)
        self.trash_tree.pack(fill="both", expand=True)
        self.restore_button = ttk.Button(memory, text="選択した画像を復元", command=self._restore)
        self.restore_button.pack(anchor="e", pady=(9, 0))
        self.memory_label = self._label(memory, "作業記憶: 空", muted=True, justify="left", anchor="w", wraplength=570)
        self.memory_label.pack(fill="x", pady=(10, 0))

    def _build_right(self, parent: tk.Frame) -> None:
        self._label(parent, "次の一手", size=13, bold=True).pack(anchor="w")
        self.pending_label = self._label(parent, "依頼が届くと、候補がここに並びます。", muted=True,
                                         wraplength=255, justify="left", anchor="w")
        self.pending_label.pack(fill="x", pady=(9, 8))
        approval_row = tk.Frame(parent, bg=COLORS["panel"])
        approval_row.pack(fill="x", pady=(0, 9))
        self.approve_button = ttk.Button(approval_row, text="承認して実行", style="Accent.TButton",
                                         command=self._approve, state="disabled")
        self.approve_button.pack(side="left", fill="x", expand=True)
        self.reject_button = ttk.Button(approval_row, text="拒否", command=lambda: self._command("approve", False), state="disabled")
        self.reject_button.pack(side="right", padx=(6, 0))
        candidate_holder = tk.Frame(parent, bg=COLORS["bg"])
        candidate_holder.pack(fill="x")
        self.candidate_canvas = tk.Canvas(candidate_holder, bg=COLORS["bg"], highlightthickness=0, height=152, width=220)
        self.candidate_canvas.pack(side="left", fill="x", expand=True)
        self.candidate_scroll = ttk.Scrollbar(candidate_holder, orient="vertical", command=self.candidate_canvas.yview)
        self.candidate_canvas.configure(yscrollcommand=self.candidate_scroll.set)
        self.candidate_canvas.bind("<MouseWheel>", lambda event: self.candidate_canvas.yview_scroll(-int(event.delta/120), "units"))
        self.candidate_canvas.bind("<Configure>", lambda event: self._draw_candidates())
        self.candidate_caption = self._label(parent, "数字は候補ごとの選択確率", muted=True, size=9)
        self.candidate_caption.pack(anchor="w", pady=(4, 12))
        self._label(parent, "気づいたことを伝える", bold=True).pack(anchor="w")
        feedbacks = (("OK", "ok"), ("他の候補を", "wrong"), ("惜しい", "close"), ("戻して", "undo"), ("ここ大事", "important"))
        feedback_grid = tk.Frame(parent, bg=COLORS["panel"])
        feedback_grid.pack(fill="x", pady=(6, 10))
        self.feedback_buttons = []
        for index, (label, kind) in enumerate(feedbacks):
            button = ttk.Button(feedback_grid, text=label, command=lambda k=kind: self._feedback(k))
            self.feedback_buttons.append(button)
            button.grid(row=index // 3, column=index % 3, sticky="ew", padx=(0, 4), pady=(0, 4))
        for col in range(3):
            feedback_grid.columnconfigure(col, weight=1)
        self.node_label = self._label(parent, "操作ノードを選択すると詳細を表示", muted=True,
                                      wraplength=255, justify="left", anchor="w")
        self.node_label.pack(fill="x", pady=(5, 4))
        self.approval_check = ttk.Checkbutton(parent, text="このノードは必ず承認", variable=self.node_approval,
                                             command=self._node_approval_changed, state="disabled")
        self.approval_check.pack(anchor="w")
        self.node_run_button = ttk.Button(parent, text="このノードから実行", command=self._run_selected, state="disabled")
        self.node_run_button.pack(fill="x", pady=(6, 12))
        self.connection_detail = "接続を確認中…"

    def _build_timeline(self, parent: tk.Misc) -> None:
        holder = tk.Frame(parent, bg=COLORS["bg"], padx=16, pady=10)
        holder.pack(side="bottom", fill="x")
        self.timeline_title = self._label(holder, "観察と実行の履歴", size=11, bold=True)
        self.timeline_title.pack(anchor="w", pady=(0, 7))
        self.timeline_canvas = tk.Canvas(holder, bg=COLORS["bg"], height=118, highlightthickness=0)
        self.timeline_canvas.pack(fill="x")
        scrollbar = ttk.Scrollbar(holder, orient="horizontal", command=self.timeline_canvas.xview)
        scrollbar.pack(fill="x", pady=(3, 0))
        self.timeline_canvas.configure(xscrollcommand=scrollbar.set)
        self.timeline_canvas.create_text(12, 50, text="普段どおりPCを操作すると、画面と操作がここに残ります。",
                                         anchor="w", fill=COLORS["muted"], font=(FONT, 11))

    def _command(self, method: str, *args: Any, urgent: bool = False, **kwargs: Any) -> None:
        if not self._updating:
            if method in ('save_recording', 'organize_recording'):
                self._organization_error = None
                saving=method=='save_recording'
                self._organization_queued = {'id': 'queued', 'state': 'running','stage':'saving' if saving else 'waiting',
                    'started_monotonic': time.monotonic(), 'detail': '記録を保存しています。' if saving else '全履歴の手順整理を受け付けました。'}
                self._render_organization(self._organization_queued)
            self.commands.submit(method, *args, urgent=urgent, **kwargs)

    def _render_organization(self, progress):
        from .organization import organization_notice
        notice = organization_notice(progress)
        if not notice:
            self.organization_bar.stop()
            self._organization_animating = False
            self.organization_card.pack_forget()
            return
        self.organization_card.pack(fill='x', pady=(0, 8))
        self.organization_title.configure(text=notice['title'], fg=COLORS[notice['color']])
        self.organization_detail.configure(text=notice['detail'])
        self.organization_elapsed.configure(text=notice['elapsed'])
        if notice['busy'] and not self._organization_animating:
            self.organization_bar.pack(fill='x', pady=(7, 0))
            self.organization_bar.start(18)
            self._organization_animating = True
        elif not notice['busy']:
            self.organization_bar.stop()
            self.organization_bar.pack_forget()
            self._organization_animating = False

    def _observation_changed(self) -> None:
        enabled = self.observing.get()
        if not enabled:
            self._cancel_approval_timer()
            self._cancel_request_timer()
            self.overlay.hide()
            self.preview.delete("all")
            self.preview.create_text(20, 35, text="完全オフ · 見ない、聞かない、操作しない、学習しない",
                                     anchor="w", fill=COLORS["muted"], font=(FONT, 11))
        self._command("set_observing", enabled, urgent=not enabled)

    def _toggle_recording(self):
        if self._updating:return
        if self._recording_pending:return
        self._recording_pending=True
        self.recording_button.configure(state='disabled')
        recording=self.snapshot.get('recording',False) and self.snapshot.get('observing',False)
        self._recording_pending_kind='finish' if recording else 'start'
        self._start_notice_due=not recording
        self._command('save_recording' if recording else 'start_recording')

    def _stop_recording_for_secret(self):
        """The same full off as 「完全オフ」, offered where a password is about to be typed."""
        self._off()
        message='記録を止めました。それまでの記録は残っています。入力が終わったら「記録を開始」を押してください。'
        self.notice.configure(text=message,fg=COLORS['yellow'])
        self.execution_overlay.notify(message,buttons=(('記録を開始',self._toggle_recording),))

    def _home_action(self, action):
        if action=='toggle_recording':self._toggle_recording()
        elif action=='stop_recording':self._stop_recording_for_secret()
        elif action=='stop':self._stop()
        elif action=='approve':self._approve()
        elif action=='reject':self._command('approve',False)
        elif action=='resume':self._command('set_enabled',True)
        elif action=='toggle_microphone':
            voice=self.snapshot.get('voice') or {}
            self._command('set_microphone',not bool(voice.get('listening') or self.snapshot.get('microphone')))

    def _primary_action(self):
        primary=self._home.get('primary')
        if primary and primary[1] and primary[2]:self._home_action(primary[1])

    def _pet_recording_menu(self):
        """Recording items for てるてる's right-click and tray menus, from the current state."""
        key=self._home.get('key')
        if key=='recording':
            return [('記録を終了して保存',self._toggle_recording),
                    ('記録を止める（パスワード入力前）',self._stop_recording_for_secret)]
        if key in ('idle','off','error'):return [('記録を開始',self._toggle_recording)]
        return []

    def _tell_input_state(self, state):
        """てるてる says once that a recording has stopped receiving input, and
        once that it receives it again: the main window is rarely in view."""
        lost=bool(state.get('input_lost'))
        if lost==getattr(self,'_input_lost_told',False):return
        from .home_view import INPUT_LOST_NOTICE, INPUT_BACK_NOTICE
        notify=getattr(self.execution_overlay,'notify',None)
        if notify and (lost or state['key']=='recording'):
            if notify(INPUT_LOST_NOTICE if lost else INPUT_BACK_NOTICE) is False:return   # hidden for now: say it later
        self._input_lost_told=lost

    def _render_home(self, snapshot, organization):
        from .home_view import home_state, start_notice
        approval_enabled=self.selected_evidence is None and snapshot.get('mode')!='off'
        state=home_state(snapshot,organization=organization,approval_enabled=approval_enabled,
                         command_pending=getattr(self,'_recording_pending_kind',None) if self._recording_pending else None)
        self._home=state
        if getattr(self,'_start_notice_due',False) and not self._recording_pending:
            # Once, after 「記録を開始」 has answered (the microphone is started by
            # then): what is kept (screen, speech, copies) and what waits.
            self._start_notice_due=False
            notify=getattr(self.execution_overlay,'notify',None)
            if notify and state['key']=='recording':notify(start_notice(snapshot))
        self._tell_input_state(state)
        color=COLORS[state['color']]
        if self._changed('home_text',[state['title'],state['detail'],state['warning'],state['color']]):
            self.home_title.configure(text=state['title'],fg=COLORS['text'] if state['color']=='muted' else color)
            self.home_dot.delete('all')
            self.home_dot.create_oval(3,3,17,17,fill=color,outline='')
            self.home_detail.configure(text=state['detail'])
            if state['warning']:
                self.home_warning.configure(text=state['warning'])
                if not self.home_warning.winfo_manager():
                    self.home_warning.pack(fill='x',pady=(8,0),after=self.home_detail)
            else:self.home_warning.pack_forget()
            self.root.title(state['window_title'])
        primary=state['primary']
        if primary:
            self.primary_button.configure(text=primary[0],state='normal' if primary[2] else 'disabled')
            if not self.primary_button.winfo_manager():
                self.primary_button.pack(side='left',before=self.secondary_frame)
        else:self.primary_button.pack_forget()
        # Rebuild helper buttons only when they change, never under a pending click.
        if self._changed('home_buttons',state['secondary']):
            for child in self.secondary_frame.winfo_children():child.destroy()
            for label,action in state['secondary']:
                ttk.Button(self.secondary_frame,text=label,
                           command=lambda a=action:self._home_action(a)).pack(side='left',padx=(0,8))

    def _load_view_prefs(self):
        try:values=json.loads(self._view_prefs_path.read_text(encoding='utf-8')) if self._view_prefs_path else {}
        except (OSError,ValueError):values={}
        return values if isinstance(values,dict) else {}

    def _save_view_prefs(self):
        if not self._view_prefs_path:return
        try:self._view_prefs_path.write_text(json.dumps(self._view_prefs,ensure_ascii=False),encoding='utf-8')
        except OSError:pass

    def _set_details(self, shown, *, save=True):
        """Open or fold 「詳しい操作」; folded, the window shrinks to the home card."""
        if shown:
            # After the footer in the packing order, so the footer keeps its row and
            # the details get what is left. Packed right after the home card, the
            # details took the whole height and pushed 「詳しい操作を閉じる」 out of
            # the window, even when it was maximized.
            self.details.pack(fill='both',expand=True,after=self.footer)
            self.details_button.configure(text='詳しい操作を閉じる ▴')
            left,top,right,bottom=self._work_area()
            self.root.minsize(min(1100,right-left),min(740,bottom-top))
            if not self._details_shown:
                # The home card sits above the old workspace, so allow a little more height.
                default=f"1450x{min(1000,max(740,self.root.winfo_screenheight()-80))}"
                self.root.geometry(self._fit_work_area(self._view_prefs.get('expanded_size') or default))
        else:
            if self._details_shown and self.root.state()=='normal':
                self._view_prefs['expanded_size']=f'{self.root.winfo_width()}x{self.root.winfo_height()}'
            if self.root.state()=='zoomed':self.root.state('normal')
            self.details.pack_forget()
            self.details_button.configure(text='詳しい操作 ▾')
            self.root.minsize(640,240)
            self.root.geometry('')
        opened=bool(shown) and not self._details_shown
        self._details_shown=bool(shown)
        if opened:
            # Folded, these were not drawn; draw them from the current state
            # and read a fresh one now rather than at the folded interval.
            for name in self.HEAVY_VIEWS:self._signatures.pop(name,None)
            if getattr(self,'snapshot',None):self.root.after_idle(lambda:self.snapshot and self._render(self.snapshot))
            worker=getattr(self,'snapshot_worker',None)
            if worker is not None and hasattr(worker,'wake'):worker.wake()
        if save:
            self._view_prefs['details']=self._details_shown
            self._save_view_prefs()

    @staticmethod
    def _work_area():
        """The main screen without the taskbar, less the title bar and borders Tk's WxH leaves out."""
        from .pet import win32
        left,top,right,bottom=win32.work_area()
        return left,top,right-16,bottom-60

    def _fit_work_area(self, size):
        """「詳しい操作」's WxH kept on the main screen, moved up/left if it would run off it."""
        left,top,right,bottom=self._work_area()
        try:width,height=(int(v) for v in str(size).split('+')[0].split('x'))
        except ValueError:width,height=1450,740
        width,height=max(640,min(width,right-left)),max(240,min(height,bottom-top))
        x,y=self.root.winfo_x(),self.root.winfo_y()
        if not (left<=x<right and top<=y<bottom):
            return f'{width}x{height}'   # on another monitor: leave it where it is
        return f'{width}x{height}+{max(left,min(x,right-width))}+{max(top,min(y,bottom-height))}'

    def _toggle_details(self):
        self._set_details(not self._details_shown)

    def _hide_window(self):
        """× minimizes; てるてる says R10 is still running and how to come back or quit."""
        if self.closed:return
        self.root.iconify()
        key=self._home.get('key')
        if key in ('organizing','operating','approval','pending'):return  # てるてる already shows this
        doing={'recording':'（記録中）','off':'（完全オフ・記録していません）'}.get(key,'（記録していません）')
        self.execution_overlay.notify('アプリの画面をしまいました。アプリは動いたままです'+doing+'。\n'
            '戻すとき: タスクバーのアプリ、またはてるてるを右クリック →「記録画面」\n'
            '終わるとき:「アプリを終了」',
            buttons=(('記録画面',self._show_recording_workspace),('アプリを終了',self._request_quit)))

    def _request_quit(self):
        """Confirm before quitting in the middle of a recording or an organization."""
        if self.closed:return
        key=self._home.get('key')
        questions={'recording':'記録中です。終了すると記録はそこで止まります。\n'
                               'それまでに保存した操作は残りますが、まだ整理されていません。\n'
                               '普段は「記録を終了して保存」を押し、保存を確認してから終了します。\n\nアプリを終了しますか？',
                   'organizing':'記憶を整理しています。終了すると整理は中断されます。\n'
                                '記録は消えません。次回「全履歴から手順を整理」で再試行できます。\n\nアプリを終了しますか？',
                   'pending':'記録の開始または保存の途中です。終了すると、処理中の入力や最後の結果画面を保存できない場合があります。\n\nアプリを終了しますか？'}
        if key in questions:
            self._show_recording_workspace()
            if not messagebox.askyesno('アプリを終了',questions[key],icon='warning',default='no',parent=self.root):
                return
        self.close()

    def _stop(self) -> None:
        self._cancel_approval_timer()
        self._cancel_request_timer()
        self.execution_overlay.cancel_pending()
        self._command("stop", urgent=True)
        self.notice.configure(text="停止を要求しました。次の操作を止めています。", fg=COLORS["yellow"])

    def _point_rem(self):
        if self.controller.rem_active:
            self.controller.pause_execution()
            self._command('pause_rem_point',urgent=True)

    def _rem_tasks(self,tasks):
        window=tk.Toplevel(self.root);window.title('監視付きREM練習')
        window.geometry('760x420')
        tk.Label(window,text='練習する既存の手順を選び、操作を見守ってください。新規ノードは記録しません。',wraplength=700).pack(pady=10)
        listing=tk.Listbox(window,font=(FONT,10));listing.pack(fill='both',expand=True,padx=12)
        choices=[t for t in tasks if t['entries']]
        for task in choices:listing.insert('end',task['label'])
        def start():
            selected=listing.curselection()
            if not selected:return
            task=choices[selected[0]];window.destroy()
            self.root.iconify();self._command('start_rem',task['id'])
        ttk.Button(window,text='監視して練習を開始',command=start).pack(pady=10)
        def mask_result():
            from .business import components
            selected=listing.curselection()
            if not selected:return
            task=self.controller.business.tasks[choices[selected[0]]['id']]
            marker=next((m for m in components(task['completion']) if m.get('template')),None)
            if marker:self._mask_dialog(marker['template'],marker.get('ignore_rects',[]),lambda rects:self._command('set_result_mask',task['id'],rects))
        ttk.Button(window,text='選択した手順の結果画像マスク',command=mask_result).pack(pady=5)

    def _edit_visual_mask(self):
        node=self._selected_node_data()
        if not node:return
        observations=self.controller.store.observations(node['id'])
        path=next((o.crop_path for o in observations if o.crop_path),None)
        if not path:
            self.notice.configure(text='対象の矩形画像がありません。');return
        self._mask_dialog(path,(node.get('metadata') or {}).get('visual_ignore_rects',[]),lambda rects:self._command('set_visual_mask',node['id'],rects))

    def _mask_dialog(self,path,initial,save):
        with Image.open(path) as picture:picture=picture.convert('RGB')
        scale=min(2.,900/picture.width,550/picture.height)
        window=tk.Toplevel(self.root);window.title('照合で無視する変動部分を指定')
        tk.Label(window,text='日付など毎回変わる部分をドラッグ。対象名・操作結果の目印は残してください。').pack(padx=12,pady=8)
        canvas=tk.Canvas(window,width=round(picture.width*scale),height=round(picture.height*scale));canvas.pack()
        photo=ImageTk.PhotoImage(picture.resize((round(picture.width*scale),round(picture.height*scale))))
        canvas.image=photo;canvas.create_image(0,0,image=photo,anchor='nw')
        rectangles=list(initial);start=[]
        def draw():
            canvas.delete('mask')
            for x,y,w,h in rectangles:canvas.create_rectangle(x*scale,y*scale,(x+w)*scale,(y+h)*scale,outline='red',fill='red',stipple='gray50',tags='mask')
        def release(event):
            if not start:return
            x,y=start.pop();a,b=sorted((x,event.x/scale));d,e=sorted((y,event.y/scale))
            if b-a>=1 and e-d>=1:rectangles.append([max(0,int(a)),max(0,int(d)),int(b-a),int(e-d)])
            draw()
        canvas.bind('<ButtonPress-1>',lambda event:start.append((event.x/scale,event.y/scale)))
        canvas.bind('<ButtonRelease-1>',release)
        draw()
        ttk.Button(window,text='マスクを消す',command=lambda:(rectangles.clear(),draw())).pack(side='left',padx=12,pady=8)
        ttk.Button(window,text='保存',command=lambda:(save(rectangles),window.destroy())).pack(side='right',padx=12,pady=8)

    def _show_rem_point(self):
        if getattr(self,'_rem_point_window',None) and self._rem_point_window.winfo_exists():return
        window=tk.Toplevel(self.root);self._rem_point_window=window
        window.overrideredirect(True);window.attributes('-topmost',True);window.attributes('-alpha',.22)
        window.configure(bg='#2e83bf')
        window.geometry(f'{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0')
        tk.Label(window,text='正しい場所をクリックしてください（下のアプリにはクリックしません）',bg='#2e83bf',fg='white',font=(FONT,16,'bold')).pack(pady=95)
        from .pet import win32
        if not win32.exclude_from_capture(window):
            window.destroy();self._stop();return
        def selected(event):
            x,y=event.x_root,event.y_root
            self.controller.rem.pending_point='matching'
            window.destroy()
            self.root.after(120,lambda:self._command('correct_rem_point',x,y))
        window.bind('<Button-1>',selected)
        window.bind('<Escape>',lambda event:(window.destroy(),self._stop()))

    def _off(self) -> None:
        self._cancel_approval_timer()
        self._cancel_request_timer()
        self.execution_overlay.cancel_pending()
        self.observing.set(False)
        self._observation_changed()
        self.notice.configure(text='画面・音声・入力・学習をすべて停止します。',fg=COLORS['yellow'])

    def _cancel_approval_timer(self) -> None:
        if self._approval_timer:
            self.root.after_cancel(self._approval_timer)
            self._approval_timer = None

    def _approve(self) -> None:
        if self._approval_timer or not self.snapshot.get("pending"):
            return
        self._approval_target=None
        if getattr(self.controller,'native',False):
            from .native import desktop_target
            self._approval_target=desktop_target(getattr(self.controller,'own_hwnd',None))
            if self._approval_target is None:
                self.notice.configure(text='操作対象の画面を確認できないため、承認を送信しません。',fg=COLORS['yellow'])
                return
        self.approve_button.configure(state="disabled")
        self.root.iconify()
        # Let the approved desktop target become visible before the controller's
        # fresh pixel check. Never raise this workspace after an action finishes.
        self._approval_timer = self.root.after(250, self._send_approval)

    def _send_approval(self) -> None:
        self._approval_timer = None
        if not self.closed and self.snapshot.get("mode") != "off":
            target=getattr(self,'_approval_target',None)
            if target is not None:
                from .native import restore_desktop_target
                if not restore_desktop_target(target):
                    self.root.deiconify()
                    self.notice.configure(text='操作対象に入力先を戻せないため、承認を送信しません。',fg=COLORS['yellow'])
                    return
            self._command("approve", True)

    def _cancel_request_timer(self) -> None:
        if self._request_timer:
            self.root.after_cancel(self._request_timer)
            self._request_timer = None

    def _request(self, start_node_id: str | None = None) -> None:
        goal = self.goal_input.get("1.0", "end-1c").strip()
        if not goal:
            self.notice.configure(text="してほしいことを左の入力欄に書いてください。", fg=COLORS["yellow"])
            self.goal_input.focus_set()
            return
        self.selected_evidence = None
        self._desktop_request("request", goal, start_node_id=start_node_id, variables=dict(self.variables))

    def _desktop_request(self, method: str, *args: Any, **kwargs: Any) -> None:
        self._cancel_request_timer()
        if not self.snapshot.get('observing',False):
            message='アプリは完全オフです。「アプリを再開（記録しない）」で依頼を有効にできます。'
            self.notice.configure(text=message,fg=COLORS['yellow'])
            self.execution_overlay.rejected(message)
            return
        target=None
        if getattr(self.controller,'native',False):
            from .native import desktop_target
            target=desktop_target(getattr(self.controller,'own_hwnd',None))
            if target is None:
                message='アプリの下にある実行対象の画面を確認できません。対象画面を開いてから依頼してください。'
                self.notice.configure(text=message,fg=COLORS['yellow'])
                self.execution_overlay.rejected(message)
                return
        try:self.execution_overlay.begin(str(args[0]) if args else '依頼を確認しています',
                                         (self.snapshot.get('execution') or {}).get('id'))
        except Exception as exc:
            self.notice.configure(text=str(exc),fg=COLORS['red']);return
        self.root.iconify()

        def send() -> None:
            self._request_timer = None
            if not self.closed and self.snapshot.get("mode") != "off":
                if target is not None:
                    from .native import restore_desktop_target
                    if not restore_desktop_target(target):
                        message='実行対象の画面に入力先を戻せないため、依頼を開始しませんでした。'
                        self.execution_overlay.rejected(message)
                        self.root.deiconify();self.notice.configure(text=message,fg=COLORS['yellow'])
                        return
                    self.controller.store.log_event('desktop_target_handoff',target)
                self._command(method, *args, **kwargs)

        self._request_timer = self.root.after(250, send)

    def _show_recording_workspace(self):
        self.root.deiconify();self.root.lift()

    def _selected_node_data(self) -> dict[str, Any] | None:
        node = next((n for n in self.snapshot.get("nodes", []) if str(n.get("id")) == self.selected_node), None)
        if node is None:
            self.notice.configure(text="先にグラフか一覧で操作ノードを選択してください。", fg=COLORS["yellow"])
        return node

    def _editor(self, title: str, explanation: str, initial: dict[str, Any],
                save: Callable[[dict[str, Any], tk.Toplevel, ttk.Button, tk.StringVar], None]) -> None:
        window = tk.Toplevel(self.root)
        window.title(APP_NAME + " · " + title)
        window.configure(bg=COLORS["panel"], padx=18, pady=14)
        window.geometry(f"760x610+{self.root.winfo_rootx()+40}+{self.root.winfo_rooty()+40}")
        window.transient(self.root)
        self._label(window, title, size=13, bold=True).pack(anchor="w")
        self._label(window, explanation, muted=True, justify="left", wraplength=715).pack(fill="x", pady=(8, 12))
        holder = tk.Frame(window, bg=COLORS["panel"])
        holder.pack(fill="both", expand=True)
        text = self._text(holder, height=14)
        text.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(holder, orient="vertical", command=text.yview)
        scroll.pack(side="right", fill="y")
        text.configure(yscrollcommand=scroll.set)
        text.insert("1.0", json.dumps(initial, ensure_ascii=False, indent=2, default=str))
        feedback = tk.StringVar(value="")
        tk.Label(window, textvariable=feedback, bg=COLORS["panel"], fg=COLORS["yellow"],
                 wraplength=715, justify="left").pack(fill="x", pady=(9, 4))
        bar = tk.Frame(window, bg=COLORS["panel"])
        bar.pack(fill="x", pady=(6, 0))

        def submit() -> None:
            try:
                value = json.loads(text.get("1.0", "end-1c"))
                if not isinstance(value, dict):
                    raise ValueError("JSON オブジェクト { ... } を入力してください。")
                save(value, window, button, feedback)
            except (ValueError, TypeError) as exc:
                feedback.set(str(exc))

        button = ttk.Button(bar, text="保存する", style="Accent.TButton", command=submit)
        button.pack(side="left")
        ttk.Button(bar, text="閉じる", command=window.destroy).pack(side="right")

    def _submit_dialog(self, method: str, window: tk.Toplevel, button: ttk.Button,
                       feedback: tk.StringVar, *args: Any, **kwargs: Any) -> None:
        button.configure(state="disabled")
        feedback.set("保存しています…")
        self._dialog_results[method] = (window, button, feedback)
        self._command(method, *args, **kwargs)

    def _edit_variables(self) -> None:
        def save(value: dict[str, Any], window: tk.Toplevel, button: ttk.Button, feedback: tk.StringVar) -> None:
            if len(value) > 8 or len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > 8192:
                raise ValueError("実行時の作業記憶は 8 個の変数・合計 8 KB までです。")
            self.variables = value
            self.variables_button.configure(text=f"変数 {len(value)}" if value else "変数")
            window.destroy()

        self._editor("実行するたびに渡す値", '例: {"report_title": "今日の日報"}。ノードの args で kind を "slot"、value を変数名にすると受け取れます。', self.variables, save)

    def _edit_node(self) -> None:
        node = self._selected_node_data()
        if node is None:
            return
        editable = {key: node.get(key, {} if key in {"args", "expected", "metadata"} else False if key == "requires_approval" else "")
                    for key in ("label", "args", "requires_approval", "expected", "metadata")}

        def save(value: dict[str, Any], window: tk.Toplevel, button: ttk.Button, feedback: tk.StringVar) -> None:
            if value.keys() - editable.keys():
                raise ValueError("編集できる項目: label, args, requires_approval, expected, metadata")
            self._submit_dialog("update_node", window, button, feedback, node["id"], value)

        self._editor("操作ノードの詳細", '一ノード一操作を保ち、ラベル・引数・期待結果を編集します。引数は {"kind": "fixed", "value": 値, "type": 型}。変数を使う場合は kind を "slot"、value を変数名にします。', editable, save)

    def _remember_condition(self) -> None:
        node=self._selected_node_data()
        if not node: return
        window=tk.Toplevel(self.root); window.title(f'{APP_NAME} · 画面条件を覚える')
        window.configure(bg=COLORS['panel'],padx=16,pady=16)
        window.geometry(f'660x660+{self.root.winfo_rootx()+50}+{self.root.winfo_rooty()+50}')
        window.transient(self.root)
        roles={'入力先のフォーカス':'focus','IMEの入力モード':'ime','スクロール位置':'viewport',
               '操作を始められる画面':'ready','目的達成の目印':'completion'}
        role=ttk.Combobox(window,values=list(roles),state='readonly'); role.current(0); role.pack(fill='x')
        self._label(window,'記憶した画面から、確認する領域をドラッグで選びます。',muted=True).pack(fill='x',pady=6)
        canvas=tk.Canvas(window,width=620,height=350,bg=COLORS['bg'],highlightthickness=0); canvas.pack(fill='both',expand=True)
        path=node.get('observation_image')
        photo=self._photo(path,620,350)
        native=(1,1)
        selection={'region':None,'start':None,'box':None}
        if photo and path:
            window._condition_photo=photo
            canvas.create_image(0,0,image=photo,anchor='nw')
            with Image.open(path) as image: native=image.size
            def down(event):
                selection['start']=(event.x,event.y)
                if selection['box']: canvas.delete(selection['box'])
            def drag(event):
                if selection['start'] is None: return
                x,y=selection['start']
                if selection['box']: canvas.delete(selection['box'])
                selection['box']=canvas.create_rectangle(x,y,event.x,event.y,outline=COLORS['blue'],width=2)
            def up(event):
                if selection['start'] is None: return
                x,y=selection['start']; x0,x1=sorted((max(0,min(x,photo.width())),max(0,min(event.x,photo.width()))))
                y0,y1=sorted((max(0,min(y,photo.height())),max(0,min(event.y,photo.height()))))
                if x1>x0 and y1>y0:
                    selection['region']=[round(x0*native[0]/photo.width()),round(y0*native[1]/photo.height()),
                                         round((x1-x0)*native[0]/photo.width()),round((y1-y0)*native[1]/photo.height())]
            canvas.bind('<ButtonPress-1>',down); canvas.bind('<B1-Motion>',drag); canvas.bind('<ButtonRelease-1>',up)
        self._label(window,'画面にある文字で確認する場合は入力してください。IMEは「あ」「A」など。',muted=True,wraplength=620).pack(fill='x',pady=8)
        text=ttk.Entry(window); text.pack(fill='x')
        feedback=self._label(window,'画像を使う場合は文字欄を空にします。',muted=True); feedback.pack(fill='x',pady=8)
        def change_source(event=None):
            nonlocal photo,native
            image_path=node.get('observation_after') if roles[role.get()]=='completion' else path
            photo=self._photo(image_path,620,350)
            canvas.delete('all'); selection.update(region=None,start=None,box=None)
            if photo:
                window._condition_photo=photo; canvas.create_image(0,0,image=photo,anchor='nw')
                with Image.open(image_path) as original: native=original.size
                feedback.configure(text='操作後の画面で目印を選びます。' if roles[role.get()]=='completion' else '操作前の画面で条件を選びます。')
            else: feedback.configure(text='操作後の観察画像がまだありません。',fg=COLORS['yellow'])
        role.bind('<<ComboboxSelected>>',change_source)
        def save():
            if not text.get().strip() and not selection['region']:
                feedback.configure(text='確認する画像領域を選んでください。',fg=COLORS['yellow']); return
            self._command('remember_condition',node['id'],roles[role.get()],text.get().strip(),selection['region'])
            window.destroy()
        ttk.Button(window,text='この条件を覚える',command=save).pack(fill='x')

    def _connect_nodes(self) -> None:
        node = self._selected_node_data()
        if node is None:
            return
        nodes = self.snapshot.get("nodes") or []
        choices = {f"{item_label(n)}  [{str(n['id'])[:8]}]": str(n["id"]) for n in nodes}
        window = tk.Toplevel(self.root)
        window.title(f"{APP_NAME} · 有向エッジをつなぐ")
        window.configure(bg=COLORS["panel"], padx=18, pady=16)
        window.geometry(f"610x490+{self.root.winfo_rootx()+50}+{self.root.winfo_rooty()+50}")
        window.transient(self.root)
        self._label(window, "出発: " + item_label(node), size=12, bold=True).pack(anchor="w")
        self._label(window, "到着するノード", muted=True).pack(anchor="w", pady=(13, 5))
        target = ttk.Combobox(window, values=list(choices), state="readonly")
        target.pack(fill="x")
        if choices:
            target.current(0)
        self._label(window, "接続の種類", muted=True).pack(anchor="w", pady=(12, 5))
        kinds = {"通常の順序": "normal", "条件分岐": "branch", "繰り返し": "loop", "戻るための操作": "return", "エラーへの対応": "error"}
        kind = ttk.Combobox(window, values=list(kinds), state="readonly")
        kind.current(0)
        kind.pack(fill="x")
        self._label(window, '条件 (JSON)。無条件は {}。例: {"slot": "saved", "op": "eq", "value": true}',
                    muted=True, wraplength=560, justify="left").pack(fill="x", pady=(12, 5))
        condition = self._text(window, height=5)
        condition.insert("1.0", "{}")
        condition.pack(fill="both", expand=True)
        feedback = tk.StringVar(value="戻る操作も、独立した一方向の矢印として保存します。")
        tk.Label(window, textvariable=feedback, fg=COLORS["yellow"], bg=COLORS["panel"], wraplength=565,
                 justify="left").pack(fill="x", pady=9)
        bar = tk.Frame(window, bg=COLORS["panel"])
        bar.pack(fill="x")

        def submit() -> None:
            try:
                value = json.loads(condition.get("1.0", "end-1c"))
                if not isinstance(value, dict):
                    raise ValueError("条件は JSON オブジェクトにしてください。")
                self._submit_dialog("connect_nodes", window, button, feedback, node["id"],
                                    choices[target.get()], kind=kinds[kind.get()], condition=value)
            except (ValueError, KeyError) as exc:
                feedback.set(str(exc))

        button = ttk.Button(bar, text="矢印をつなぐ", style="Accent.TButton", command=submit)
        button.pack(side="left")
        ttk.Button(bar, text="閉じる", command=window.destroy).pack(side="right")

    def _split_node(self) -> None:
        node = self._selected_node_data()
        if node is None:
            return
        context = simpledialog.askstring("文脈でノードを分ける", "この操作を区別する目的や状況を入力してください。\n例: 送信せず下書きにする", parent=self.root)
        if context and context.strip():
            self._command("split_node", node["id"], context.strip())

    def _rehearse(self) -> None:
        node = self._selected_node_data()
        if node is None:
            return
        if not self.observing.get():
            self.notice.configure(text="観察をオンにしてからリハーサルを開始してください。", fg=COLORS["yellow"])
            return
        goal = self.goal_input.get("1.0", "end-1c").strip() or item_label(node)
        self._desktop_request("rehearse", node["id"], goal)

    def _send_message(self) -> None:
        value = self.message_input.get().strip()
        if value:
            if value.lower() in {"ストップ", "止めて", "停止", "stop", "見ないで", "聞かないで"}:
                self._cancel_approval_timer()
                self._cancel_request_timer()
                self._command("message", value, urgent=True)
            elif value == "戻して":
                self._desktop_request("message", value)
            else:
                self._command("message", value)
            self.message_input.delete(0, "end")

    def _mark_task(self) -> None:
        label = self.task_name.get().strip()
        if label:
            self._command("mark_task", label)
            self.task_name.delete(0, "end")
        else:
            self.notice.configure(text="例:「日報を開く」のように操作列の名前を入力してください。", fg=COLORS["yellow"])

    def _review_utterance(self) -> None:
        utterances=self.snapshot.get('utterances') or []
        if not utterances:
            self.notice.configure(text='確認する発話はまだありません。',fg=COLORS['muted']); return
        window=tk.Toplevel(self.root)
        window.title(f'{APP_NAME} · 発話の確認')
        window.configure(bg=COLORS['panel'],padx=16,pady=16)
        window.geometry(f'660x350+{self.root.winfo_rootx()+50}+{self.root.winfo_rooty()+50}')
        window.transient(self.root)
        choices={f"{display_time(item['created_at'])} · {item['text'][:65]} [{item['id'][:8]}]":item for item in utterances}
        selected=ttk.Combobox(window,values=list(choices),state='readonly')
        selected.pack(fill='x'); selected.current(0)
        text=self._text(window,height=5); text.pack(fill='both',expand=True,pady=8)
        labels={'雑談・質問':'chat','実演の説明':'narration','実行を依頼':'request','訂正・制約':'correction'}
        kind=ttk.Combobox(window,values=list(labels),state='readonly'); kind.pack(fill='x')
        def refresh(event=None):
            item=choices[selected.get()]; review=(item.get('reviews') or [item])[-1]
            text.delete('1.0','end'); text.insert('1.0',review.get('text',item['text']))
            intent=review.get('intent',item['intent']); intent=intent['kind'] if isinstance(intent,dict) else intent
            kind.set(next((label for label,value in labels.items() if value==intent),'雑談・質問'))
        selected.bind('<<ComboboxSelected>>',refresh); refresh()
        self._label(window,'「実行を依頼」で保存すると、この依頼を開始します。原音と元の認識結果は保持します。',muted=True,wraplength=600).pack(fill='x',pady=8)
        def save():
            self._command('review_utterance',choices[selected.get()]['id'],text.get('1.0','end-1c'),labels[kind.get()])
            window.destroy()
        ttk.Button(window,text='この内容と用途で保存',command=save).pack(fill='x')

    def _feedback(self, kind: str) -> None:
        preferred = self.selected_candidate if kind in {"wrong", "close"} else None
        if kind == "undo":
            self._desktop_request("feedback", kind, preferred_node_id=None)
        else:
            self._command("feedback", kind, preferred_node_id=preferred)

    def _node_approval_changed(self) -> None:
        if self.selected_node:
            self._command("set_node_approval", self.selected_node, self.node_approval.get())

    def _run_selected(self) -> None:
        if not self.selected_node:
            return
        if not self.goal_input.get("1.0", "end-1c").strip():
            node = next((n for n in self.snapshot.get("nodes", []) if str(n.get("id")) == self.selected_node), {})
            self.goal_input.insert("1.0", item_label(node))
        self._request(start_node_id=self.selected_node)

    def _restore(self) -> None:
        selected = self.trash_tree.selection()
        if selected:
            self._command("restore", selected[0])
        else:
            self.notice.configure(text="復元する画像を一覧から選択してください。", fg=COLORS["yellow"])

    def _register_window(self) -> None:
        if self.closed:
            return
        hwnd = self.root.winfo_id()
        if os.name == "nt":
            user32 = ctypes.windll.user32
            user32.GetParent.argtypes = [ctypes.c_void_p]
            user32.GetParent.restype = ctypes.c_void_p
            hwnd = user32.GetParent(hwnd) or hwnd
        self._command("set_own_window", int(hwnd))
        self._send_own_region()

    def _schedule_own_region(self, event: tk.Event) -> None:
        if event.widget != self.root or self.closed:
            return
        compact=self.root.winfo_height()<900
        if getattr(self,'_compact',None)!=compact:
            self._compact=compact
            self.timeline_canvas.configure(height=40 if compact else 118)
            self._recording_summary()
        # Home card labels keep a fixed width: the folded window takes its
        # natural size, so tying their wrap to the window would feed back.
        if self._details_shown:
            self.recording_label.configure(wraplength=max(500,self.root.winfo_width()-80))
        if self._own_region_timer:
            self.root.after_cancel(self._own_region_timer)
        self._own_region_timer = self.root.after(150, self._send_own_region)

    def _recording_summary(self):
        text=getattr(self,'_recording_text','')
        if getattr(self,'_compact',False) and len(text.splitlines())>2:
            text='\n'.join(text.splitlines()[:2])+' · 詳細は「記憶の整理」へ'
        self.recording_label.configure(text=text)

    def _send_own_region(self) -> None:
        self._own_region_timer = None
        if not self.closed:
            if self.root.state() in {"iconic", "withdrawn"}:
                self._command("set_own_region", None)
                return
            self._command("set_own_region", [self.root.winfo_rootx(), self.root.winfo_rooty(),
                                             self.root.winfo_width(), self.root.winfo_height()])

    def _unmapped(self, event: tk.Event) -> None:
        if event.widget == self.root and not self.closed:
            self._command("set_own_region", None)

    def _mapped(self, event: tk.Event) -> None:
        if event.widget == self.root and not self.closed:
            self._send_own_region()

    def _poll(self) -> None:
        if self.closed:
            return
        while True:
            try:
                method, result, error = self.commands.results.get_nowait()
                # A finished command changes state: read it now, not at the interval.
                if hasattr(self.snapshot_worker,'wake') and method not in {
                        "set_own_window","set_own_region","set_execution_region","set_execution_regions","probe_connections"}:
                    self.snapshot_worker.wake()
                if method in ('save_recording', 'organize_recording'):
                    self._organization_queued = None
                    if error:
                        self._organization_error = {'state': 'failed', 'detail': str(error)}
                if method in ('set_observing','start_recording','save_recording'):self._recording_pending=False
                if method=='request' and (error or not result):
                    self.execution_overlay.rejected(str(error) if error else self.controller.status)
            except queue.Empty:
                break
            dialog = self._dialog_results.pop(method, None)
            if dialog:
                window, button, feedback = dialog
                if window.winfo_exists():
                    if error:
                        feedback.set(str(error))
                        button.configure(state="normal")
                    else:
                        window.destroy()
            if error:
                self.notice.configure(text=f"{method}: {error}", fg=COLORS["red"])
            elif method=='set_enabled' and result:
                self.execution_overlay.resumed()
            elif method in ('save_recording', 'organize_recording'):
                from .organization import organization_notice
                notice = organization_notice(self.controller.organization)
                if notice:
                    self.notice.configure(text=notice['title'], fg=COLORS[notice['color']])
            elif method=='inspect_knowledge':
                from .knowledge_view import KnowledgeWindow
                window=getattr(self,'knowledge_window',None)
                if window is None or not window.window.winfo_exists():
                    self.knowledge_window=KnowledgeWindow(self.root,
                        lambda revision:self._command('inspect_knowledge',revision),self._show_evidence)
                self.knowledge_window.show(result)
            elif method=='list_rem_tasks':self._rem_tasks(result)
            elif method=='correct_rem_point' and result.get('state')=='ambiguous':
                choice=tk.Toplevel(self.root);choice.title('近い既存ノードを選んでください')
                for candidate in result['candidates']:
                    ttk.Button(choice,text=candidate['label'],command=lambda oid=candidate['id']:(choice.destroy(),self._command('confirm_rem_candidate',oid))).pack(fill='x',padx=10,pady=4)
            elif method == "dream":
                if isinstance(result,dict):
                    meanings=result.get('retrospective',{})
                    groups=meanings.get('groups',[])
                    linked=[g for g in groups if g.get('state')=='linked']
                    pending=[g for g in groups if g.get('state')!='linked']
                    text=f"後からの説明: 関連付け {len(linked)}件 / 保留 {len(pending)}件\n"
                    text+='\n'.join('関連付け: '+g['text'][:100] for g in linked)
                    text+='\n'+'\n'.join('保留: '+g['text'][:100] for g in pending)
                    if meanings.get('state')=='deferred':text+='\n照合を保留: '+str(meanings.get('reason',''))[:150]
                    if result.get('state')=='cancelled':text='記憶の整理を停止しました。'
                    self._set_text(self.dream_result,text.strip())
                else:self._set_text(self.dream_result,str(result))
                skipped = isinstance(result, dict) and result.get("state") in ("skipped","cancelled")
                remaining=(result.get('knowledge',{}).get('holdout',{}).get('deferred',0) if isinstance(result,dict) else 0)
                self.notice.configure(text="記憶の整理は完了していません。状態欄を確認してください。" if skipped else
                    (f"知識を保存しました。画像の検証は残り{remaining}件です。" if remaining else "記憶の整理が完了しました。"),
                                      fg=COLORS["yellow"] if skipped or remaining else COLORS["accent"])
            elif method not in {"set_own_window", "set_own_region", "set_execution_region", "probe_connections"}:
                self.notice.configure(text="反映しました。", fg=COLORS["muted"])
        try:
            # Minimized or hidden, the full state is read less often and the
            # live preview image is not made at all.
            try:visible=self.root.state()!='iconic' and bool(self.root.winfo_viewable())
            except Exception:visible=True
            details=getattr(self,'_details_shown',False)
            self.snapshot_worker.interval=(2. if details else 5.) if visible else 10.
            if hasattr(self.controller,'preview_wanted'):
                self.controller.preview_wanted=bool(visible and details and self._preview_tab_shown())
            result=self.snapshot_worker.take()
            if result:
                snapshot,error=result
                if error:raise error
                self.snapshot=snapshot
            # Live execution/proposals must not wait for a full graph scan.
            live=self.controller.ui_state((self.snapshot.get('stats') or {}).get('semantic')) if hasattr(self.controller,'ui_state') else {}
            second=int(time.monotonic())
            if self.snapshot and (result or live!=self._last_live_state or second!=self._last_render_second):
                self.snapshot={**self.snapshot,**live}
                self._render_full=bool(result)
                try:self._render(self.snapshot)
                finally:self._render_full=True
                self._last_live_state=live;self._last_render_second=second
        except Exception as exc:
            self.status_label.configure(text=f"状態の取得に失敗しました: {exc}", fg=COLORS["red"])
        self.root.after(100, self._poll)

    def _poll_presentation(self):
        if self.closed:return
        def display(kind,payload):
            if kind=='preview':
                if self.execution_overlay.preview(payload) is False:raise RuntimeError('操作の予告を表示できません。')
            elif kind=='look':self.execution_overlay.show_look(payload['image_path'],payload.get('focus'),payload.get('note',''))
            elif kind=='prepare_capture':
                self.overlay.hide()
                if self.execution_overlay.prepare_capture() is False:
                    raise RuntimeError('てるてるの撮影除外を確認できません。')
            elif kind=='prepare_input':
                self.overlay.hide()
                if self.execution_overlay.prepare_input(payload.get('point')) is False:
                    raise RuntimeError('操作前にてるてるの表示を退避できません。')
            elif kind=='restore':self.execution_overlay.restore_input()
            elif kind=='record_step':self.execution_overlay.record_step(payload)
            self.root.update_idletasks()
            self.controller.set_execution_regions(self.execution_overlay.regions)
        self.controller.presentation.drain(display)
        self.root.after(25,self._poll_presentation)

    def _changed(self, name: str, value: Any) -> bool:
        signature = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        changed = self._signatures.get(name) != signature
        self._signatures[name] = signature
        return changed

    def _preview_tab_shown(self) -> bool:
        try:return self.tabs.index("current") == 0
        except Exception:return False

    # Drawn only while 「詳しい操作」 is open, from a newly read full state.
    HEAVY_VIEWS = ("messages", "graph", "timeline", "trash", "preview")

    def _render(self, snapshot: dict[str, Any]) -> None:
        """A newly read state is drawn in full (``_render_full``). The
        once-a-second live refresh only updates the card, texts and buttons;
        graphs, the history strip and other drawings wait for a new full
        state, and are not drawn while 「詳しい操作」 is folded."""
        heavy = getattr(self, "_render_full", True) and self._details_shown
        self._updating = True
        try:
            mode = snapshot.get("mode", "off")
            point_window=getattr(self,'_rem_point_window',None)
            if not (snapshot.get('rem') or {}).get('active') and point_window and point_window.winfo_exists():point_window.destroy()
            if (snapshot.get('rem') or {}).get('pointing') is True:self._show_rem_point()
            if (snapshot.get('organization') or {}).get('state') == 'running' and not getattr(self, '_organization_error', None):
                self._organization_queued = None
            organization = getattr(self, '_organization_error', None) or getattr(self, '_organization_queued', None) or snapshot.get('organization')
            self._render_organization(organization)
            readiness=snapshot.get('readiness') or {}
            self.readiness_label.configure(text=readiness.get('title','モデルを準備しています')+'\n'+readiness.get('detail',''),
                fg=COLORS['accent'] if readiness.get('ready') else COLORS['red'] if readiness.get('mood')=='oops' else COLORS['yellow'])
            try:self.execution_overlay.update(snapshot)
            except Exception as exc:
                self.controller.machine.cancel.set()
                self.commands.submit('stop',urgent=True)
                self.root.deiconify();self.notice.configure(text='実行表示を開けないため停止しました: '+str(exc),fg=COLORS['red'])
            regions=self.execution_overlay.regions
            if self._changed('execution_regions',regions):self.controller.set_execution_regions(regions)
            mode_text, mode_color = MODE_LABELS.get(mode, (str(mode), "muted"))
            self.mode_badge.configure(text="●  " + mode_text, fg=COLORS[mode_color])
            self.status_label.configure(text=str(snapshot.get("status", "")), fg=COLORS["muted"])
            from .execution_notice import execution_notice
            outcome=execution_notice(snapshot.get('execution'))
            if outcome:
                self.execution_label.configure(text=outcome['text'],fg=COLORS[outcome['color']])
                if not self.execution_label.winfo_manager():
                    self.execution_label.pack(fill='x',padx=16,pady=(0,6),before=self.organization_holder)
            else:self.execution_label.pack_forget()
            self.observing.set(bool(snapshot.get("observing", mode != "off")))
            self.remote_input.set(bool(snapshot.get('record_remote_input',False)))
            self.record_on_start.set(bool(snapshot.get('record_on_start',False)))
            recording=bool(snapshot.get('recording') and snapshot.get('observing'))
            busy=mode in {'organizing','running','awaiting_approval','suspended','rem','rem_feedback'}
            self._render_home(snapshot,organization)
            session=snapshot.get('recording_session') or {}
            from .recording_report import recording_origin,recording_detail,teaching_notice
            labels={'recording':'記録中','saved':'保存済み','waiting':'整理待ち','organizing':'整理中','complete':'整理完了','failed':'整理失敗','interrupted':'中断','deferred':'整理保留','empty':'記録なし'}
            state_label=labels.get(session.get('state'),'記録待ち')
            if session.get('state')=='complete' and session.get('pending'): state_label='操作整理済み・未処理あり'
            text=f"{recording_origin(session)} · {state_label} · 保存 {len(session.get('observation_ids',[]))}操作"
            if session.get('state')=='saved':
                text+=' · 全履歴の手順整理は後で行えます'
            elif session.get('target_observations'):
                text+=f" · 整理対象 {session['target_observations']}操作（過去分を含む） · 未整理・保留 {'あり' if session.get('pending') else 'なし'}"
            execution_saved=session.get('execution_observations',0)
            if execution_saved:text+=f' · うちアプリの実行 {execution_saved}操作'
            if 'pending_index_observations' in session:
                text+=f" · 検索索引待ち {session['pending_index_observations']}操作"
            knowledge=snapshot.get('knowledge') or {}
            remaining=knowledge.get('holdout',{}).get('deferred',session.get('pending_knowledge_observations',0))
            text+=f" · 画像の検証待ち {remaining}件 · 記録対象はメインモニター"
            if knowledge.get('revision_id'):
                counts=knowledge.get('counts',{})
                text+=f"\n整理した知識: {counts.get('procedures',0)}手順 / {counts.get('families',0)}操作 / {counts.get('slots',0)}入力変数"
                text+=f" · 版 {knowledge['revision_id'][-12:]}"
                text+=f"\n技能・仕事 {counts.get('abstractions',0)} / 仮説 {counts.get('claims',0)} / 物理入力の欄 {counts.get('physical_fields',0)}"
            skills=snapshot.get('skill_learning',{})
            if skills:
                text+=f"\n技能の整理: 保存 {skills.get('ready',0)} / 保留 {skills.get('deferred',0)}"
            health=snapshot.get('recording_health',{})
            if recording:
                detected=health.get('physical_inputs',0)+health.get('external_inputs',0)
                text+=f" · 入力検出 {detected}件 / 受付 {health.get('accepted_inputs',0)}件"
                if not detected and not execution_saved:text+='（まだ入力を確認できていません）'
                elif not health.get('accepted_inputs',0):text+='（入力が除外されています。設定・対象画面を確認）'
            teaching=teaching_notice(snapshot.get('memory_teaching'))
            if teaching:text=teaching+'\n'+text
            self._recording_text=text+'\n'+recording_detail(session)
            self._recording_summary()
            if session.get('state') not in ('recording','waiting','organizing'):
                self._set_text(self.dream_result,text+'\n'+recording_detail(session))
            self.microphone.set(bool(snapshot.get("microphone", False)))
            if "approval_mode" in snapshot or "require_approval" in snapshot:
                self.approval_mode.set(bool(snapshot.get("approval_mode", snapshot.get("require_approval"))))
            nodes = snapshot.get("nodes") or []
            edges = snapshot.get("edges") or []
            counts = snapshot.get("counts") or {}
            index=(snapshot.get('stats') or {}).get('semantic') or {}
            self.count_label.configure(text=f"記憶 {counts.get('nodes', len(nodes))}  ·  接続 {counts.get('edges', len(edges))}  ·  観察 {counts.get('observations', len(snapshot.get('timeline') or []))}  ·  検索待ち {index.get('pending_observations',0)}")
            episodes=snapshot.get('demonstrations') or []
            if episodes:
                episode=episodes[0]
                self.demonstration_label.configure(text=('実演中: ' if episode.get('ended_at') is None else '記憶した実演: ')+episode['purpose']+'\n'+str(len(episode['node_ids']))+'操作')
            links=snapshot.get('retrospective_links') or []
            supported=[item for item in links if item.get('state')=='supported']
            if supported:
                meanings=list(dict.fromkeys(item['text'] for item in supported))
                self.demonstration_label.configure(text='後からの説明を過去の操作に関連付け: '+str(len(meanings))+'件\n'+meanings[-1][:150])
            self.run_button.configure(state="normal" if self.observing.get() else "disabled")
            memory_state = "normal" if self.observing.get() and mode not in {"running", "awaiting_approval"} else "disabled"
            self.dream_button.configure(state='disabled' if busy else memory_state)
            self.restore_button.configure(state=memory_state)
            session = snapshot.get("session") or {}
            goal = session.get("goal") or "現在の目的はありません"
            constraints = session.get("constraints") or []
            self.goal_label.configure(text="目的: " + str(goal) + ("\n条件: " + " / ".join(map(str, constraints)) if constraints else ""))
            messages = session.get("messages") or snapshot.get("messages") or []
            if heavy and self._changed("messages", messages):
                lines = []
                for message in messages[-80:]:
                    if isinstance(message, dict):
                        role = {"user": "あなた", "assistant": APP_NAME, "system": APP_NAME}.get(str(message.get("role")), APP_NAME)
                        purpose={'chat':'会話','narration':'実演の説明','request':'実行依頼','correction':'訂正'}.get(message.get('intent'),'')
                        lines.append(f"{role}"+(' · '+purpose if purpose else '')+(' · 要確認' if message.get('uncertain') else '')+f"\n{message.get('text') or message.get('content') or ''}")
                    else:
                        lines.append(str(message))
                self._set_text(self.conversation, "\n\n".join(lines) or "日常の操作から手続きを覚えます。\n\n覚えた作業を頼んだり、途中で助言したりできます。")
                self.conversation.see("end")
            pending = snapshot.get("pending")
            if pending:
                label = item_label(pending)
                self.pending_label.configure(text="承認待ち\n" + label + "\n" + str(pending.get("description") or pending.get("reason") or pending.get("message") or "画面の対象を確認して承認してください。"), fg=COLORS["yellow"])
                approval_key = str(pending.get("approval_id") or pending.get("id") or json.dumps(
                    [session.get("id"), pending.get("node_id"), pending.get("args")], sort_keys=True, default=str))
                if mode == "awaiting_approval" and approval_key != self._announced_approval:
                    self._announced_approval = approval_key
                    self.selected_candidate = None
                    self.selected_evidence = None
                    self.tabs.select(0)
            else:
                self._announced_approval = None
                self.pending_label.configure(text=outcome['text'] if outcome else
                    "実行する候補を確認できます。" if snapshot.get("candidates") else "依頼が届くと、候補がここに並びます。",
                    fg=COLORS[outcome['color']] if outcome else COLORS['muted'])
            approval_state = "normal" if pending and mode != "off" and self.selected_evidence is None else "disabled"
            self.approve_button.configure(state=approval_state)
            self.reject_button.configure(state=approval_state)
            self._history_controls()
            if self._changed("candidates", [snapshot.get("candidates") or [], (pending or {}).get("node_id")]):
                candidate_ids = {str(c.get("node_id")) for c in snapshot.get("candidates", [])}
                if self.selected_candidate not in candidate_ids:
                    self.selected_candidate = None
                self._draw_candidates()
            if heavy and self._changed("graph", [nodes, edges, snapshot.get("route"),snapshot.get('retrospective_links'),snapshot.get('route_learning')]):
                self._draw_graph()
                self._update_node_tree(nodes)
            if heavy and self._changed("timeline", snapshot.get("timeline") or []):
                self._draw_timeline(snapshot.get("timeline") or [])
            path = (pending or {}).get("image_path") or snapshot.get("latest_frame_path")
            if self._details_shown:
                try:
                    frame_stamp = Path(path).stat().st_mtime_ns if path else None
                except OSError:
                    frame_stamp = None
                preview_state = [mode == "off", path, frame_stamp, snapshot.get("focus"), snapshot.get("target"), self.selected_evidence]
                if self._changed("preview", preview_state):
                    self._draw_preview()
            self._update_selected_node()
            self._render_connections()
            trash = snapshot.get("trash") or snapshot.get("archived_observations") or []
            if heavy and self._changed("trash", trash):
                selection = self.trash_tree.selection()
                self.trash_tree.delete(*self.trash_tree.get_children())
                for entry in trash:
                    entry_id = str(entry.get("id") or entry.get("observation_id") or "")
                    if entry_id and not self.trash_tree.exists(entry_id):
                        self.trash_tree.insert("", "end", iid=entry_id, values=(item_label(entry), entry.get("reason") or "一時保管"))
                if selection and self.trash_tree.exists(selection[0]):
                    self.trash_tree.selection_set(selection[0])
            memory = snapshot.get("memory") or {}
            self.memory_label.configure(text="作業記憶: " + (json.dumps(memory, ensure_ascii=False, default=str)[:320] if memory else "空"))
            business=snapshot.get('business') or {}
            if self._changed('business',business):
                tasks=business.get('tasks',[]);runs=business.get('runs',[])
                self.business_label.configure(text=f'業務の記憶候補: {len(tasks)}件 · 手順の登録や実演の開始・終了指定は不要です。')
                lines=[]
                ordered=sorted(tasks,key=lambda t:(t['status']!='observed_result',
                    {'browser_workflow':0,'control_result':1}.get(t.get('kind'),2),not bool(t['entities'].get('host'))))
                for task in ordered[:12]:
                    subject=task['entities'].get('host') or '対象未特定'
                    result='、'.join(task['effects'])
                    lines.append('・'+subject+' / '+(result[:127]+'…' if len(result)>130 else result))
                    if task.get('purposes'):lines.append('  説明: '+task['purposes'][0]['text'][:100])
                    if task.get('variables'):lines.append('  毎回の入力: '+str(len(task['variables']))+'項目（出どころを確認）')
                if runs:
                    run=runs[0];m=run['metrics']
                    state={'completed':'結果確認済み','paused':'保留','stopped':'停止','unresolved':'記録不足'}.get(run['state'],run['state'])
                    lines.append(f"直近: {state} · {m['actions']}操作 · 確認要求{m['confirmation_requests']}回 · 訂正{m['corrections']}回 · 復旧{m['recoveries']}回")
                self._set_text(self.business_details,'\n'.join(lines) or '操作後の画面変化と説明を待っています。')
            self._update_overlay()
        finally:
            self._updating = False

    def _render_connections(self) -> None:
        connections = self.snapshot.get("connections")
        if isinstance(connections, dict):
            connections = [{"name": key, **(value if isinstance(value, dict) else {"status": value})} for key, value in connections.items()]
        if not connections:
            model = self.snapshot.get("model") or {}
            if isinstance(model, dict):
                connections = [{"name": key, "status": value} for key, value in model.items()]
        lines = []
        for connection in connections or []:
            status = connection.get("status", "未確認")
            status = {True: "接続済み", False: "未接続"}.get(status, status) if isinstance(status, bool) else status
            if isinstance(status, str):
                status = {"ready": "接続済み", "unavailable": "未接続", "checking": "確認中", "starting": "起動中", "off": "オフ"}.get(status, status)
            lines.append(f"{connection.get('name', '接続')}: {status}")
            if connection.get("detail"):
                lines.append("  " + str(connection["detail"])[:160])
        self.connection_detail = "\n".join(lines) or "未確認"
        summary = " · ".join(line for line in lines if not line.startswith("  "))
        self.count_label.configure(text=self.count_label.cget("text").split("\n")[0] + "\n" + summary[:90])

    def _connection_details(self) -> None:
        window = tk.Toplevel(self.root)
        window.title(f"{APP_NAME} · 接続状態")
        window.configure(bg=COLORS["panel"], padx=20, pady=18)
        window.geometry(f"580x300+{self.root.winfo_rootx()+40}+{self.root.winfo_rooty()+80}")
        window.transient(self.root)
        self._label(window, self.connection_detail, anchor="nw", justify="left", wraplength=530).pack(fill="both", expand=True)
        ttk.Button(window, text="再確認する", command=lambda: (self._command("probe_connections"), window.destroy())).pack(side="left")
        ttk.Button(window, text="閉じる", command=window.destroy).pack(side="right")

    def _draw_candidates(self) -> None:
        canvas = self.candidate_canvas
        canvas.delete("all")
        historical = self.selected_evidence is not None
        event = getattr(self, "_evidence", {}) if historical else {}
        candidates = (event.get("candidates") if historical else self.snapshot.get("candidates")) or []
        self.candidate_caption.configure(text="この履歴の候補確率（閲覧中）" if historical else "数字は候補ごとの選択確率")
        width = max(canvas.winfo_width(), 220)
        if not candidates:
            canvas.configure(height=100)
            self.candidate_scroll.pack_forget()
            canvas.create_text(14, 35, text="この履歴に候補確率はありません" if historical else "候補はまだありません", anchor="w", fill=COLORS["muted"], font=(FONT, 10))
            return
        canvas.configure(height=max(100, min(5, len(candidates)) * 43 + 12), scrollregion=(0, 0, width, len(candidates)*43+12))
        if len(candidates) > 5:
            self.candidate_scroll.pack(side="right", fill="y")
        else:
            self.candidate_scroll.pack_forget()
        for index, candidate in enumerate(candidates):
            y = 10 + index * 43
            node_id = str(candidate.get("node_id") or candidate.get("id") or "")
            selected = node_id == str(event.get("node_id", "")) if historical else node_id == self.selected_candidate or candidate.get("selected", False) or node_id == str((self.snapshot.get("pending") or {}).get("node_id", ""))
            value = probability(candidate.get("probability"))
            color = COLORS["accent"] if selected else COLORS["blue"]
            tag = f"candidate_{index}"
            canvas.create_rectangle(4, y - 4, width - 4, y + 36, fill=COLORS["card"] if selected else COLORS["bg"], outline="", tags=tag)
            canvas.create_text(10, y, text=item_label(candidate)[:24], anchor="nw", fill=COLORS["text"], font=(FONT, 9), tags=tag)
            canvas.create_text(width - 9, y, text=probability_label(candidate.get("probability")), anchor="ne", fill=color, font=(FONT, 9, "bold"), tags=tag)
            canvas.create_rectangle(10, y + 24, width - 12, y + 28, fill=COLORS["line"], outline="", tags=tag)
            canvas.create_rectangle(10, y + 24, 10 + (width - 22) * value, y + 28, fill=color, outline="", tags=tag)
            if not historical:
                canvas.tag_bind(tag, "<Button-1>", lambda event, n=node_id: self._select_candidate(n))

    def _select_candidate(self, node_id: str) -> None:
        self.selected_candidate = node_id
        self._select_node(node_id)
        self._draw_candidates()
        self.notice.configure(text="候補を選択しました。「違う」などの訂正時に、この候補を伝えます。", fg=COLORS["muted"])

    def _draw_graph(self) -> None:
        self.graph.delete("all")
        nodes = self.snapshot.get("nodes") or []
        edges = self.snapshot.get("edges") or []
        route=self.snapshot.get("route") or {}
        explanation_edges=[]
        for link in self.snapshot.get('retrospective_links') or []:
            if link.get('state')!='supported':continue
            anchors=[r for r in link.get('anchor_references',[]) if r.get('node_id')]
            if not anchors:continue
            anchor=min(anchors,key=lambda r:r.get('at') or 0)['node_id']
            for target in dict.fromkeys(r['node_id'] for r in link['references'] if r.get('node_id')):
                if anchor!=target:explanation_edges.append({'source':anchor,'target':target,'explanation':True})
        explanation_edges=list({(e['source'],e['target']):e for e in explanation_edges}.values())
        if self.route_only.get() and route.get('nodes'):
            nodes=route['nodes'];edges=route.get('edges',[])
        elif self.explanations_only.get():
            related={n for e in explanation_edges for n in (e['source'],e['target'])}
            nodes=[n for n in nodes if n['id'] in related]
            edges=[e for e in edges if e['source'] in related and e['target'] in related]
        positions = graph_positions(nodes, edges)
        scale = self._graph_scale
        route_ids={n['id'] for n in route.get('nodes',[])}
        caption=f"{len(nodes)} ノードを表示 · 矢印が次の操作"
        if route_ids:caption+=f" · 抽出経路 {len(route_ids)}操作"
        if self.explanations_only.get() and not self.route_only.get():caption+=' · 紫の点線は後からの説明（実行経路ではありません）'
        self.graph_caption.configure(text=caption)
        learned=self.snapshot.get('route_learning',{})
        self.route_caption.configure(text=(f"観察から自動抽出: {route.get('goal','')}\n完了の目印: {route.get('completion',{}).get('text_evidence','結果の画像')} · 経路を青で表示" if route_ids else "普段の操作から、依頼に使える経路と完了の目印を探します。")+
            (f"\n学習した再実行: 成功{learned.get('verified_runs',0)}件・失敗{learned.get('failed_runs',0)}件" if learned.get('verified_runs') or learned.get('failed_runs') else ''))
        if not nodes:
            self.graph.create_text(30, 60, text="まだ記憶がありません。\n普段のクリックやキー入力から、グラフが育ちます。", anchor="w",
                                   fill=COLORS["muted"], font=(FONT, 11))
            return
        for edge in [*edges,*(explanation_edges if self.explanations_only.get() and not self.route_only.get() else [])]:
            source, target = edge_endpoints(edge)
            if source not in positions or target not in positions:
                continue
            x1, y1 = positions[source]
            x2, y2 = positions[target]
            if source == target:
                points = (x1 + 45, y1 - 15, x1 + 75, y1 - 55, x1 + 10, y1 - 55, x1 - 10, y1 - 25)
            elif x2 <= x1:
                points = (x1, y1 + 29, x1 + 40, y1 + 65, x2 - 40, y2 + 65, x2, y2 + 29)
            else:
                points = (x1 + 75, y1, x2 - 75, y2)
            self.graph.create_line(*(p * scale for p in points), fill='#b59aff' if edge.get('explanation') else COLORS["line"], width=2,
                                   dash=(5,4) if edge.get('explanation') else (),arrow="last", arrowshape=(8, 10, 4), smooth=True)
            if edge.get("probability") is not None:
                self.graph.create_text((x1 + x2) / 2 * scale, ((y1 + y2) / 2 - 10) * scale,
                                       text=f"{probability(edge['probability']):.0%}", fill=COLORS["muted"], font=(FONT, 8))
        current = str((self.snapshot.get("pending") or {}).get("node_id") or "")
        for index, node in enumerate(nodes):
            node_id = str(node.get("id") or "")
            if node_id not in positions:
                continue
            x, y = positions[node_id]
            tag = f"node_{index}"
            chosen = node.get('metadata',{}).get('original_node_id',node_id) == self.selected_node
            color = COLORS["accent"] if chosen else COLORS["yellow"] if node_id == current else COLORS["blue"] if node_id in route_ids else COLORS["line"]
            self.graph.create_rectangle((x - 75) * scale, (y - 28) * scale, (x + 75) * scale, (y + 28) * scale,
                                        fill=COLORS["card"], outline=color, width=2, tags=tag)
            self.graph.create_text(x * scale, (y - 8) * scale, text=item_label(node)[:19],
                                   fill=COLORS["text"], font=(FONT, max(8, int(10 * scale))), tags=tag)
            primitive = node.get("primitive") or node.get("kind") or ""
            if isinstance(primitive, dict):
                primitive = primitive.get("kind") or primitive.get("type") or ""
            primitive = getattr(primitive, "value", primitive)
            detail = PRIMITIVE_LABELS.get(str(primitive), str(primitive))
            if node.get("requires_approval", node.get("approval_required", False)):
                detail += " · 承認"
            self.graph.create_text(x * scale, (y + 13) * scale, text=detail[:24], fill=COLORS["muted"],
                                   font=(FONT, max(7, int(8 * scale))), tags=tag)
            self.graph.tag_bind(tag, "<Button-1>", lambda event, n=node_id: self._select_node(n))
        bbox = self.graph.bbox("all")
        if bbox:
            self.graph.configure(scrollregion=(min(0, bbox[0] - 30), min(0, bbox[1] - 30), bbox[2] + 40, bbox[3] + 40))

    def _zoom_graph(self, multiplier: float) -> None:
        self._graph_scale = min(1.8, max(0.5, self._graph_scale * multiplier))
        self._draw_graph()

    def _update_node_tree(self, nodes: list[dict[str, Any]]) -> None:
        existing = set(self.node_tree.get_children())
        active = set()
        for node in reversed(nodes):
            node_id = str(node.get("id") or "")
            if not node_id:
                continue
            active.add(node_id)
            values = (item_label(node), "必須" if node.get("requires_approval", node.get("approval_required", False)) else "—")
            if node_id in existing:
                self.node_tree.item(node_id, values=values)
            else:
                self.node_tree.insert("", "end", iid=node_id, values=values)
        for node_id in existing - active:
            self.node_tree.delete(node_id)

    def _tree_node_selected(self, event: tk.Event | None = None) -> None:
        selected = self.node_tree.selection()
        if selected and selected[0] != self.selected_node:
            self._select_node(selected[0])

    def _select_node(self, node_id: str) -> None:
        route_node=next((n for n in (self.snapshot.get('route') or {}).get('nodes',[]) if n['id']==node_id),None)
        if route_node:node_id=route_node.get('metadata',{}).get('original_node_id',node_id)
        self.selected_node = node_id
        if self.node_tree.exists(node_id):
            self.node_tree.selection_set(node_id)
            self.node_tree.see(node_id)
        self._update_selected_node()
        self._draw_graph()

    def _update_selected_node(self) -> None:
        node = next((n for n in self.snapshot.get("nodes", []) if str(n.get("id")) == self.selected_node), None)
        if node is None:
            self.node_label.configure(text="操作ノードを選択すると詳細を表示", fg=COLORS["muted"])
            self.approval_check.configure(state="disabled")
            self.node_run_button.configure(state="disabled")
            return
        self.node_label.configure(text=item_label(node) + "\n" + str(node.get("id", ""))[:24], fg=COLORS["text"])
        self.node_approval.set(bool(node.get("requires_approval", node.get("approval_required", False))))
        self.approval_check.configure(state="normal")
        self.node_run_button.configure(state="disabled" if self.snapshot.get("mode") == "off" else "normal")

    def _photo(self, path: str | None, width: int, height: int) -> Any:
        if not path or width < 2 or height < 2:
            return None
        try:
            file_path = Path(path)
            key = (str(file_path), file_path.stat().st_mtime_ns, width, height)
            if key in self._images:
                self._images.move_to_end(key)
                return self._images[key]
            if Image is not None:
                with Image.open(file_path) as source:
                    source = source.convert("RGB")
                    source.thumbnail((width, height), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(source, master=self.root)
            else:
                photo = tk.PhotoImage(file=str(file_path), master=self.root)
                factor = max(1, math.ceil(photo.width() / width), math.ceil(photo.height() / height))
                photo = photo.subsample(factor, factor)
            self._images[key] = photo
            while len(self._images) > 120:
                self._images.popitem(last=False)
            return photo
        except (OSError, ValueError, tk.TclError):
            return None

    def _draw_timeline(self, timeline: list[dict[str, Any]]) -> None:
        canvas = self.timeline_canvas
        old_end = canvas.xview()[1] >= 0.98
        canvas.delete("all")
        self._timeline_photos.clear()
        if not timeline:
            canvas.create_text(12, 50, text="普段どおりPCを操作すると、画面と操作がここに残ります。", anchor="w",
                               fill=COLORS["muted"], font=(FONT, 11))
            canvas.configure(scrollregion=(0, 0, canvas.winfo_width(), 118))
            return
        visible = timeline[-70:]
        self.timeline_title.configure(text=f"観察と実行の履歴  ·  {len(timeline)} 件")
        for index, event in enumerate(visible):
            x = index * 170
            tag = f"evidence_{index}"
            event_id = str(event.get("id") or index)
            selected = self.selected_evidence == event_id
            canvas.create_rectangle(x + 1, 1, x + 162, 115, fill=COLORS["panel"],
                                    outline=COLORS["accent"] if selected else COLORS["line"], tags=tag)
            photo = self._photo(event.get("image_path") or event.get("screenshot_path"), 150, 67)
            if photo:
                self._timeline_photos.append(photo)
                canvas.create_image(x + 81, 37, image=photo, tags=tag)
            else:
                reason=event.get('reason') or event.get('message') or '画像なし'
                canvas.create_text(x + 81, 35, text=REASON_LABELS.get(reason,str(reason)),width=148,
                                   fill=COLORS['yellow'] if event.get('reason') else COLORS['muted'],font=(FONT,9),tags=tag)
            canvas.create_text(x + 8, 79, text=item_label(event)[:21], anchor="w", fill=COLORS["text"], font=(FONT, 9), tags=tag)
            event_time = display_time(event.get("time") or event.get("timestamp"))
            result = event.get("state") or event.get("result") or event.get("kind") or "観察"
            if isinstance(result, dict):
                result = result.get("state") or "実行結果"
            result = EVENT_LABELS.get(str(result), str(result))
            canvas.create_text(x + 8, 100, text=f"{event_time[:8]}  {str(result)[:15]}", anchor="w", fill=COLORS["muted"], font=(FONT, 8), tags=tag)
            canvas.tag_bind(tag, "<Button-1>", lambda e, entry=event, eid=event_id: self._show_evidence(entry, eid))
        canvas.configure(scrollregion=(0, 0, len(visible) * 170, 118))
        if old_end:
            canvas.xview_moveto(1.0)

    def _show_evidence(self, event: dict[str, Any], event_id: str) -> None:
        self.selected_evidence = event_id
        self.selected_candidate = None
        self._evidence = event
        if not self._details_shown:
            # The saved image is shown in 「詳しい操作」; open it for this request.
            self._set_details(True, save=False)
        self.tabs.select(0)
        if event.get("node_id"):
            self._select_node(str(event["node_id"]))
        self._draw_preview()
        self._draw_candidates()
        self._history_controls()
        self._draw_timeline(self.snapshot.get("timeline") or [])

    def _return_live(self) -> None:
        self.selected_evidence = None
        self._draw_preview()
        self._draw_candidates()
        self._history_controls()
        self._draw_timeline(self.snapshot.get("timeline") or [])

    def _history_controls(self) -> None:
        historical = self.selected_evidence is not None
        state = "normal" if not historical and self.observing.get() else "disabled"
        for button in self.feedback_buttons:
            button.configure(state=state)
        pending = self.snapshot.get("pending")
        approval_state = "normal" if pending and self.observing.get() and not historical else "disabled"
        self.approve_button.configure(state=approval_state)
        self.reject_button.configure(state=approval_state)

    def _schedule_preview(self) -> None:
        if self._preview_timer:
            self.root.after_cancel(self._preview_timer)
        self._preview_timer = self.root.after(100, self._draw_preview)

    def _draw_preview(self) -> None:
        self._preview_timer = None
        canvas = self.preview
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        is_history = self.selected_evidence is not None
        event = getattr(self, "_evidence", {}) if is_history else {}
        pending = self.snapshot.get("pending") or {}
        approval_image = pending.get("image_path") if not is_history else None
        path = (event.get("image_path") or event.get("screenshot_path")) if is_history else approval_image or self.snapshot.get("latest_frame_path")
        if self.snapshot.get("mode") == "off" and not is_history:
            self.preview_title.configure(text="完全オフ")
            self.preview_caption.configure(text="画面・音声・入力の観察、操作、学習は停止しています。保存済みの履歴は閲覧できます。")
            canvas.create_text(width / 2, height / 2, text="見ない、聞かない、操作しない、学習しない", fill=COLORS["muted"], font=(FONT, 11), width=width - 40)
            return
        self.preview_title.configure(text="保存された観察 · " + item_label(event) if is_history else "承認前の対象画面" if approval_image else "メインモニターの観察")
        self._preview_photo = self._photo(path, width - 16, height - 16)
        if not self._preview_photo:
            saved=not self.snapshot.get('recording',False) and bool((self.snapshot.get('recording_session') or {}).get('observation_ids')) and not is_history and not approval_image
            text=('記録は保存済みです。\n\n下の「観察と実行の履歴」を選ぶと、保存した画像を確認できます。' if saved else
                  '画面の到着を待っています。\n\n記録を開始して、メインモニターで普段どおり操作してください。')
            if saved:self.preview_title.configure(text='保存した記録を確認できます')
            canvas.create_text(width / 2, height / 2, text=text, justify="center", width=width - 40,
                               fill=COLORS["muted"], font=(FONT, 11))
            self.preview_caption.configure(text='記録停止中も、保存した記憶への依頼は使えます。' if saved else 'クリック・キー入力と画面を結びつけて記憶します。')
            return
        photo = self._preview_photo
        left, top = (width - photo.width()) / 2, (height - photo.height()) / 2
        canvas.create_image(left, top, image=photo, anchor="nw")
        focus = event.get("focus") if is_history else self.snapshot.get("focus")
        target = event.get("target") if is_history else self.snapshot.get("target")
        screen_width, screen_height = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        native_size = pending.get("image_size") if approval_image else self.snapshot.get("screen_size") if not is_history else None
        if native_size and len(native_size) == 2:
            screen_width, screen_height = native_size
        elif Image is not None and path:
            try:
                with Image.open(path) as source:
                    screen_width, screen_height = source.size
            except OSError:
                pass
        sx, sy = photo.width() / max(1, screen_width), photo.height() / max(1, screen_height)
        if focus and len(focus) == 4:
            x, y, w, h = focus
            canvas.create_rectangle(left + x * sx, top + y * sy, left + (x + w) * sx, top + (y + h) * sy,
                                    outline=COLORS["blue"], width=2)
        if target and len(target) == 2:
            x, y = left + target[0] * sx, top + target[1] * sy
            canvas.create_oval(x - 11, y - 11, x + 11, y + 11, outline=COLORS["red"], width=2)
            canvas.create_line(x - 16, y, x + 16, y, fill=COLORS["red"], width=2)
            canvas.create_line(x, y - 16, x, y + 16, fill=COLORS["red"], width=2)
        self.preview_caption.configure(text="履歴を表示中 ·「最新の観察に戻る」で現在の画面へ" if is_history else "青い枠: 注目領域   赤い印: 次の操作対象")

    def _update_overlay(self) -> None:
        mode = self.snapshot.get("mode", "off")
        try:
            self.overlay.update(self.show_overlay.get() and self.observing.get() and self.snapshot.get('recording',True) and mode not in {"off", "error", "running", "awaiting_approval", "suspended"},
                                self.snapshot.get("focus"), self.snapshot.get("target"))
        except (tk.TclError, OSError, ValueError) as exc:
            self.overlay.hide()
            self.show_overlay.set(False)
            self.notice.configure(text=f"視線表示を停止しました: {exc}", fg=COLORS["yellow"])

    @staticmethod
    def _set_text(widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _help(self) -> None:
        messagebox.showinfo(f"{APP_NAME} の使い方", "■ 普段の使い方（記録 → 保存 → 整理）\n"
                            "1.「記録を開始」を押し、普段どおり仕事をします。\n"
                            "2. パスワードや見せたくない情報を入力する前は「記録を止める（パスワード入力前）」。\n"
                            "   キー入力もそのまま記録されます。入力が終わったら「記録を開始」。\n"
                            "3. 一段落したら「記録を終了して保存」。詳しい手順を作るときは「記憶の整理」→「全履歴から手順を整理」。\n"
                            "4. 終わるときは「アプリを終了」。× は画面をしまうだけで、アプリは動いたままです。\n"
                            "   戻すときはタスクバーのアプリ、またはてるてるを右クリック →「記録画面」。\n"
                            "てるてるの右クリックでも、記録の開始・終了・停止ができます。\n"
                            "\n"
                            "■ 詳しい操作（「詳しい操作 ▾」で開きます）\n"
                            "1. 観察をオンにして普段の作業をします。\n"
                            "2. 作業の名前は左下で任意につけられます。名前なしでも記憶します。\n"
                            "3. してほしいことを入力し「依頼して開始」を押します。\n"
                            "4. 最初はすべての操作を確認し、承認して進めます。\n"
                            "5. OK・違う・惜しい・ここ大事で、経験を伝えます。\n\n"
                            "グラフのノードを選ぶと、承認フラグを編集できます。\n"
                            "途中から実行するときは「このノードから実行」を使います。\n"
                            "グラフ下の「詳細編集」「矢印をつなぐ」で引数や接続を編集します。\n"
                            "実行ごとに変える値は、開始ボタン横の「変数」から渡せます。\n"
                            "「記憶の整理」では画像を一時保管し、必要なら復元できます。\n\n"
                            "音声は「音声を聞く」で切り替えます。\n"
                            "記録対象はメインモニターです。動画保存は行いません。\n\n"
                            "依頼実行中の緊急停止: F12 / 実行中に表示される停止パネル\n"
                            "記録終了:「記録を終了して保存」\n完全オフ:「詳しい操作」の「完全オフ」を押す\n"
                            "オフ中は、画面・音声・入力の観察、操作、学習を停止します。", parent=self.root)

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.controller.presentation.attached=False
        self._cancel_approval_timer()
        self._cancel_request_timer()
        self.overlay.close()
        self.execution_overlay.close()
        self.commands.close()
        self.snapshot_worker.close()
        # Closing may wait for capture/model workers; never freeze Tk on exit.
        threading.Thread(target=self.controller.close, name="r10-ui-close", daemon=False).start()
        self.root.destroy()


Application = App


def run_ui(controller: Any) -> None:
    App(controller).run()


def main(controller: Any) -> None:
    run_ui(controller)
