"""一手の記録帳 — R10 がやった一手を、絵つきで並べる（D-074）。

Source: reference r10/src/r10/pet/steplog.py, copied 2026-10-15.
Only imports are adapted to Astra; the original white history UI is preserved.

ペットの左に出る小さな窓。一手ごとに 1 行:

    [押した場所の周りの絵]  3. 『mind-atlas』を押します         R10
                            → 変わらなかった              [ここから違う]

「ここから違う」を押すと、ペットは止まらずに一時停止して「どうすればいいですか」と
聞く。答えは次の一手を決めるときに渡す（何番目の一手から違ったかと一緒に）。

窓は押せるが、入力の行き先は奪わない（文字を打たないので）。r10 が撮る画面には
映らない。
"""

from __future__ import annotations

import io
import tkinter as tk
from typing import Callable

from . import win32
CHARACTER_NAME = "てるてる"

ROWS = 6  # 見せる行の数（新しいもの）
PAPER = "#ffffff"
INK = "#1f2328"
NOTE = "#656d76"
EDGE = "#d0d7de"
FONT = ("Yu Gothic UI", 9)
FONT_BOLD = ("Yu Gothic UI", 9, "bold")
GOOD, BAD, PLAIN = "#1a7f37", "#bf8700", "#656d76"


class StepLog:
    def __init__(self, root: tk.Misc, *, on_object: Callable[[object], None],
                 on_close: Callable[[], None], hidden_from_capture: bool = True):
        self.root = root
        self.on_object = on_object
        self.on_close = on_close
        self.steps: dict[str, object] = {}
        self._pictures: list = []  # Tk の絵は持っていないと消える
        win = tk.Toplevel(root)
        win.attributes('-toolwindow',True)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=EDGE)
        self.frame = tk.Frame(win, bg=PAPER)
        self.frame.pack(padx=1, pady=1)
        win.update_idletasks()
        win32.no_taskbar(win)
        if hidden_from_capture:
            win32.exclude_from_capture(win)
        self.win = win
        self.visible = False
        self.hide()

    # -- 出す・隠す -------------------------------------------------------------

    def show(self) -> None:
        self.visible = True
        self.win.attributes("-alpha", 0.97)
        self.render()

    def hide(self) -> None:
        self.visible = False
        self.win.attributes("-alpha", 0.0)
        self.win.geometry("+-4000+-4000")

    def clear(self) -> None:
        self.steps.clear()
        self.render()

    def place(self, right: int, bottom: int) -> None:
        """右下の角を (right, bottom) に合わせる（ペットの左に置く）。"""
        if not self.visible:
            return
        self.win.update_idletasks()
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        self.win.geometry(f"+{max(4, right - w)}+{max(4, bottom - h)}")

    # -- 書く -----------------------------------------------------------------

    def put(self, step) -> None:
        """一手を足す。同じ実行step IDの結果だけを更新する。"""
        self.steps[step.step_id] = step
        self.render()

    def render(self) -> None:
        for child in self.frame.winfo_children():
            child.destroy()
        self._pictures.clear()
        head = tk.Frame(self.frame, bg=PAPER)
        head.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(head, text="一手の記録（新しいものが下）", bg=PAPER, fg=NOTE,
                 font=FONT).pack(side="left")
        tk.Button(head, text="×", relief="flat", bg=PAPER, fg=NOTE, font=FONT, bd=0,
                  cursor="hand2", command=self.on_close).pack(side="right")
        shown = sorted(self.steps.values(), key=lambda step: step.n)[-ROWS:]
        if not shown:
            tk.Label(self.frame, text="まだ何もしていません", bg=PAPER, fg=NOTE, font=FONT,
                     width=46).pack(padx=8, pady=8)
        for step in shown:
            self._row(step)

    def _row(self, step) -> None:
        row = tk.Frame(self.frame, bg=PAPER)
        row.pack(fill="x", padx=8, pady=3)
        picture = _photo(step.crop)
        if picture is not None:
            self._pictures.append(picture)
            tk.Label(row, image=picture, bg=PAPER, bd=1, relief="solid").pack(side="left")
        text = tk.Frame(row, bg=PAPER)
        text.pack(side="left", fill="x", expand=True, padx=(8, 0))
        who = "人が教えた" if step.by == "人" else CHARACTER_NAME
        tk.Label(text, text=f"{step.n}. {step.line}", bg=PAPER, fg=INK, font=FONT_BOLD,
                 wraplength=270, justify="left").pack(anchor="w")
        outcome = step.outcome or "（結果はまだ）"
        colour = GOOD if step.outcome.startswith("うまく") else \
            BAD if step.outcome else PLAIN
        tk.Label(text, text=f"→{outcome}", bg=PAPER, fg=colour, font=FONT,
                 wraplength=270, justify="left").pack(anchor="w")
        foot = tk.Frame(text, bg=PAPER)
        foot.pack(fill="x")
        tk.Label(foot, text=who, bg=PAPER, fg=NOTE, font=FONT).pack(side="left")


def _photo(png: bytes):
    if not png:
        return None
    try:
        from PIL import Image, ImageTk

        image = Image.open(io.BytesIO(png))
        image.thumbnail((128, 72))
        return ImageTk.PhotoImage(image)
    except Exception:  # noqa: BLE001 - 絵が出せなくても行は出す
        return None
