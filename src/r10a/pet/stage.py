"""画面全体に重ねる透明な板 — R10 がどこで何をするか・何を見ているかを描く（D-074）。

Source: reference r10/src/r10/pet/stage.py, copied 2026-10-15.
Imports use Astra presentation helpers; additional Astra primitives have labels.

2026-10-04 の利用者の声: 「エージェントが何をしているか分かりづらい。どこでクリック
したのか、右クリックしたのか、スクロールしているのか。何を見ているのか。何をしよう
としているのか。そのひとつひとつを見せてくれないと介入もできない」。

前は左クリックの場所に赤い丸を 1.2 秒出すだけだった。いまは一手ごとに形を変える。

    左クリック      赤い丸と十字                     「押す」
    右クリック      赤い丸と、右下に小さな四角        「右クリック」
    ダブルクリック  二重の丸                         「ダブルクリック」
    ドラッグ        始めの丸から終わりの丸へ矢印      「ドラッグ」
    スクロール      回す場所に、向きの大きな矢印      「スクロール ↓ ×3」（×は目盛りの数）
    文字            打つ文字の札（押した場所のそば）  「打つ: …」
    キー            キーの札                         「キー: ctrl+s」
    見ている範囲    青い破線の枠                     「見ている: …」

人が教えた場所の一手は緑で描く。板は押されても下へ通し（click-through）、r10 が撮る
画面には映らない（:func:`r10.pet.win32.exclude_from_capture`）。
"""

from __future__ import annotations

import tkinter as tk

from . import win32

KEY = "#ff00fe"
RED = "#e5484d"
GREEN = "#1a9f50"
BLUE = "#1f6feb"
FONT = ("Yu Gothic UI", 11, "bold")
SCROLL_ARROW = {"down": (0, 1), "up": (0, -1), "left": (-1, 0), "right": (1, 0)}
SCROLL_MARK = {"down": "↓", "up": "↑", "left": "←", "right": "→"}


class Stage:
    def __init__(self, root: tk.Misc, *, hidden_from_capture: bool = True):
        self.width = root.winfo_screenwidth()
        self.height = root.winfo_screenheight()
        win = tk.Toplevel(root)
        win.attributes('-toolwindow',True)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-transparentcolor", KEY)
        win.configure(bg=KEY)
        win.geometry(f"{self.width}x{self.height}+0+0")
        canvas = tk.Canvas(win, width=self.width, height=self.height, bg=KEY,
                           highlightthickness=0)
        canvas.pack()
        win.update_idletasks()
        win32.click_through(win)
        if hidden_from_capture:
            win32.exclude_from_capture(win)
        self.win, self.canvas = win, canvas
        self._input_hidden = False
        self._hidden_from_capture = hidden_from_capture
        self.last_point: tuple[int, int] | None = None  # 文字の札を出す場所

    # -- 描く -----------------------------------------------------------------

    def clear(self, tag: str = "all") -> None:
        self.canvas.delete(tag)

    def hide_for_input(self) -> None:
        """承認後、実入力の前に板そのものを退避する。"""
        # 2026-10-06、印が合っていても押せない報告。表示板を残す道を除く（D-081）。
        self.clear()
        self.win.attributes('-alpha',0.)
        self.win.update_idletasks()
        self._input_hidden = True

    def _reveal(self) -> None:
        if self._input_hidden:
            self.win.attributes('-alpha',1.)
            win32.click_through(self.win)
            if self._hidden_from_capture:
                win32.exclude_from_capture(self.win)
            self._input_hidden = False

    def point(self, point: tuple[int, int], *, colour: str = RED, label: str = "",
              tag: str = "point") -> None:
        """押す場所の丸だけ（クリックで指したときの確かめなど）。"""
        self.clear(tag)
        self._reveal()
        x, y = point
        self._ring(x, y, 22, colour, tag)
        self._cross(x, y, colour, tag)
        if label:
            self._label(x + 30, y - 34, label, colour, tag)

    def plan(self, plan) -> None:
        """予告する一手（:class:`r10.loop.agent.Plan`）を、その形で描く。"""
        self.clear("plan")
        self._reveal()
        colour = GREEN if plan.by == "人" else RED
        tag = "plan"
        point = plan.point
        if plan.do in ("click", "double_click", "right_click", "drag") and point:
            x, y = point
            self._ring(x, y, 22, colour, tag)
            self._cross(x, y, colour, tag)
            label = {"click": "押す", "double_click": "ダブルクリック",
                     "right_click": "右クリック", "drag": "ドラッグ"}[plan.do]
            if plan.do == "double_click":
                self._ring(x, y, 32, colour, tag)
            if plan.do == "right_click":
                # マウスの右ボタンを描く（丸の右下に、右半分を塗った小さな箱）
                bx, by = x + 26, y + 18
                self.canvas.create_rectangle(bx, by, bx + 22, by + 30, outline=colour,
                                             width=3, tags=tag)
                self.canvas.create_rectangle(bx + 11, by, bx + 22, by + 13, fill=colour,
                                             outline=colour, tags=tag)
            if plan.do == "drag" and plan.to:
                tx, ty = plan.to
                self.canvas.create_line(x, y, tx, ty, fill=colour, width=5, arrow="last",
                                        arrowshape=(22, 26, 9), tags=tag)
                self._ring(tx, ty, 18, colour, tag)
            self._label(x + 34, y - 40, label, colour, tag)
            self.last_point = point
        elif plan.do == "scroll" and point:
            x, y = point
            dx, dy = SCROLL_ARROW.get(plan.direction or "down", (0, 1))
            self._ring(x, y, 14, colour, tag)
            self.canvas.create_line(x, y, x + dx * 90, y + dy * 90, fill=colour, width=9,
                                    arrow="last", arrowshape=(28, 32, 12), tags=tag)
            mark = SCROLL_MARK.get(plan.direction or "down", "↓")
            self._label(x + 24, y - 40, f"スクロール {mark} ×{plan.amount or 3}", colour, tag)
        elif plan.do == "type":
            x, y = self.last_point or (self.width // 2, 80)
            shown = plan.text if len(plan.text) <= 40 else plan.text[:40] + "…"
            self._label(x + 24, y + 26, f"打つ: {shown}", colour, tag)
        elif plan.do == "key":
            x, y = self.last_point or (self.width // 2, 80)
            self._label(x + 24, y + 26, f"キー: {plan.keys}", colour, tag)
        elif plan.do == "wait":
            self._label(self.width // 2 - 60, 60, "待っています", colour, tag)
        elif plan.do in ("move", "click_middle", "mouse_down", "mouse_up"):
            x, y = point or self.last_point or (self.width // 2, 80)
            self._ring(x, y, 22, colour, tag)
            self._cross(x, y, colour, tag)
            label = {"move": "移動", "click_middle": "中央クリック",
                     "mouse_down": "マウスボタンを押す", "mouse_up": "マウスボタンを離す"}[plan.do]
            self._label(x + 34, y - 40, label, colour, tag)

    def area(self, box: tuple[int, int, int, int] | None, note: str = "") -> None:
        """見ている範囲（青い破線の枠）。``None`` なら消す（画面全体を見ている）。"""
        self.clear("area")
        if box is None:
            return
        self._reveal()
        x1, y1, x2, y2 = box
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=BLUE, width=3, dash=(8, 5),
                                     tags="area")
        if note:
            self._label(x1, max(4, y1 - 30), f"見ている: {note}", BLUE, "area")

    # -- 部品 -----------------------------------------------------------------

    def _ring(self, x: float, y: float, r: float, colour: str, tag: str) -> None:
        self.canvas.create_oval(x - r, y - r, x + r, y + r, outline=colour, width=4, tags=tag)

    def _cross(self, x: float, y: float, colour: str, tag: str) -> None:
        for x1, y1, x2, y2 in ((x - 34, y, x - 12, y), (x + 12, y, x + 34, y),
                               (x, y - 34, x, y - 12), (x, y + 12, x, y + 34)):
            self.canvas.create_line(x1, y1, x2, y2, fill=colour, width=2, tags=tag)

    def _label(self, x: float, y: float, text: str, colour: str, tag: str) -> None:
        """白地に色の縁取りの札（どんな背景の上でも読めるように）。"""
        x = min(max(4, x), self.width - 20)
        y = min(max(4, y), self.height - 30)
        item = self.canvas.create_text(x + 8, y + 5, text=text, anchor="nw", font=FONT,
                                       fill=colour, tags=tag)
        x1, y1, x2, y2 = self.canvas.bbox(item)
        if x2 > self.width - 4:  # 右にはみ出すなら左へ寄せる
            self.canvas.move(item, self.width - 4 - x2, 0)
            x1, y1, x2, y2 = self.canvas.bbox(item)
        box = self.canvas.create_rectangle(x1 - 7, y1 - 4, x2 + 7, y2 + 4, fill="#ffffff",
                                           outline=colour, width=2, tags=tag)
        self.canvas.tag_lower(box, item)
