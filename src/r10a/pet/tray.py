"""通知領域の R10 のアイコン — タスクバー右の「隠れているインジケーター」に住む。

Source: reference r10/src/r10/pet/tray.py, copied 2026-10-15.
Astra uses a distinct window class/cache and injected callbacks, not the old app.

ペットは画面の隅に浮いているだけなので、別のモニタへ動かした・画面の外へ
出てしまった、などで見失うことがある（利用者の声、2026-10-04）。アイコンから
いつでも隠す・表示する・右下に呼び戻す・終わる、ができる。

* **左クリック**: 隠す／表示する
* **右クリック**: 献立（隠す／表示する・右下に呼び戻す・頭（ロードセット）・
  クリック性能テスト・終わる）。中身はペットが渡す（:class:`MenuItem` の並び）

pywin32（r10 がもともと使っている）だけで作る。新しい依存は足さない。
アイコンの絵はペットのドット絵から作る（:func:`icon_file`）。

アイコンの仕事は別の糸で回る（Windows のメッセージを待ち続けるため）。押された
ことはコールバックで知らせる。Tk に触るのは呼んだ側（:meth:`r10.pet.app.Pet.post`）。
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .. import teruteru_sprite as sprite
CHARACTER_NAME = "てるてる"

from ..brand import APP_NAME

CLASS = "DesktopTaskMemoryPetTray"
TIP = f"{CHARACTER_NAME} ({APP_NAME})"


@dataclass
class MenuItem:
    """献立の 1 行。``children`` があれば入れ子の献立、``label`` が空なら区切り線。"""

    label: str = ""
    action: Callable[[], None] | None = None
    checked: bool = False
    enabled: bool = True
    children: list["MenuItem"] = field(default_factory=list)


SEPARATOR = MenuItem()


def wm_tray() -> int:
    import win32con

    return win32con.WM_USER + 20


def wm_recall() -> int:
    """2 つ目の ``python pet.py`` が、動いているペットを呼び戻すときに送る。"""
    import win32con

    return win32con.WM_APP + 1


def icon_file(folder: Path | None = None) -> Path:
    """ペットの顔のアイコン（.ico）を作って置く。置いた場所を返す。"""
    from PIL import Image

    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".config")
    folder = folder or Path(base) / "desktop-task-memory"
    folder.mkdir(parents=True, exist_ok=True)
    rows, _ = sprite.frame("idle", 0)
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        for x, mark in enumerate(row):
            if mark == ".":
                continue
            colour = sprite.light("idle") if mark == "L" else sprite.PALETTE[mark]
            image.putpixel((x, y), _rgba(colour))
    path = folder / "pet.ico"
    image.resize((64, 64), Image.NEAREST).save(
        path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64)])
    return path


def _rgba(colour: str) -> tuple[int, int, int, int]:
    colour = colour.lstrip("#")
    return int(colour[0:2], 16), int(colour[2:4], 16), int(colour[4:6], 16), 255


class Tray:
    """通知領域のアイコン 1 つ。:meth:`start` で出し、:meth:`stop` で消す。"""

    def __init__(self, icon: Path, *, on_toggle: Callable[[], None],
                 on_recall: Callable[[], None], menu: Callable[[], list[MenuItem]],
                 tip: str = TIP):
        self.icon = icon
        self.tip = tip
        self.on_toggle = on_toggle
        self.on_recall = on_recall
        self.menu = menu  # 右クリックのたびに呼んで、そのときの献立をもらう
        self.hwnd = 0
        self._hicon = 0
        self._actions: dict[int, Callable[[], None]] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="r10-tray")
        self._thread.start()

    def stop(self) -> None:
        if not self.hwnd:
            return
        import win32con
        import win32gui

        try:
            win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        except Exception:  # noqa: BLE001 - もう消えていれば何もしない
            pass

    # -- 糸の中 ---------------------------------------------------------------

    def _run(self) -> None:
        import win32api
        import win32con
        import win32gui

        instance = win32api.GetModuleHandle(None)
        recreated = win32gui.RegisterWindowMessage("TaskbarCreated")
        klass = win32gui.WNDCLASS()
        klass.hInstance = instance
        klass.lpszClassName = CLASS
        # 受け手はどれも数を返す（None を返すと pywin32 が LRESULT にできずに文句を言う）
        klass.lpfnWndProc = {
            wm_tray(): self._notified,
            wm_recall(): lambda *_: _zero(self.on_recall),
            recreated: lambda *_: _zero(self._add),  # エクスプローラが立ち直ったら出し直す
            win32con.WM_COMMAND: self._command,
            win32con.WM_CLOSE: lambda hwnd, *_: _zero(lambda: win32gui.DestroyWindow(hwnd)),
            win32con.WM_DESTROY: self._destroyed,
        }
        try:
            atom = win32gui.RegisterClass(klass)
        except win32gui.error:  # 同じプロセスで 2 度目
            atom = CLASS
        self.hwnd = win32gui.CreateWindow(atom, TIP, win32con.WS_OVERLAPPED, 0, 0, 0, 0, 0, 0,
                                          instance, None)
        self._hicon = win32gui.LoadImage(instance, str(self.icon), win32con.IMAGE_ICON, 0, 0,
                                         win32con.LR_LOADFROMFILE | win32con.LR_DEFAULTSIZE)
        self._add()
        win32gui.PumpMessages()

    def _add(self) -> None:
        import win32gui

        flags = win32gui.NIF_ICON | win32gui.NIF_MESSAGE | win32gui.NIF_TIP
        data = (self.hwnd, 0, flags, wm_tray(), self._hicon, self.tip)
        try:
            win32gui.Shell_NotifyIcon(win32gui.NIM_ADD, data)
        except win32gui.error:  # もう出ている（立ち直りの知らせが 2 度来た）
            win32gui.Shell_NotifyIcon(win32gui.NIM_MODIFY, data)

    def _notified(self, hwnd, _message, _wparam, lparam):
        import win32con

        if lparam == win32con.WM_LBUTTONUP:
            self.on_toggle()
        elif lparam == win32con.WM_RBUTTONUP:
            self._menu(hwnd)
        return 0

    def _menu(self, hwnd) -> None:
        import win32con
        import win32gui

        self._actions = {}
        try:
            items = self.menu()
        except Exception:  # noqa: BLE001 - 献立が作れなくても、終わるだけは出す
            items = []
        menu = self._build(items)
        x, y = win32gui.GetCursorPos()
        # 献立の外を押したら閉じるように、先に自分を前に出す（Windows の作法）
        win32gui.SetForegroundWindow(hwnd)
        win32gui.TrackPopupMenu(menu, win32con.TPM_LEFTALIGN | win32con.TPM_BOTTOMALIGN,
                                x, y, 0, hwnd, None)
        win32gui.PostMessage(hwnd, win32con.WM_NULL, 0, 0)
        win32gui.DestroyMenu(menu)

    def _build(self, items: list[MenuItem]):
        """``MenuItem`` の並びから Windows の献立を作る（入れ子も）。"""
        import win32con
        import win32gui

        menu = win32gui.CreatePopupMenu()
        for item in items:
            if not item.label:
                win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
                continue
            flags = win32con.MF_STRING
            if item.checked:
                flags |= win32con.MF_CHECKED
            if not item.enabled:
                flags |= win32con.MF_GRAYED
            if item.children:
                win32gui.AppendMenu(menu, flags | win32con.MF_POPUP,
                                    self._build(item.children), item.label)
                continue
            number = len(self._actions) + 1
            if item.action is not None:
                self._actions[number] = item.action
            win32gui.AppendMenu(menu, flags, number, item.label)
        return menu

    def _command(self, _hwnd, _message, wparam, _lparam):
        action = self._actions.get(wparam & 0xFFFF)
        if action is not None:
            action()
        return 0

    def _destroyed(self, hwnd, *_):
        import win32gui

        try:
            win32gui.Shell_NotifyIcon(win32gui.NIM_DELETE, (hwnd, 0))
        except win32gui.error:
            pass
        win32gui.PostQuitMessage(0)
        self.hwnd = 0
        return 0


def _zero(call: Callable[[], object]) -> int:
    call()
    return 0


def recall_running() -> bool:
    """動いているペットに「出てきて」と知らせる。知らせられたら True。"""
    try:
        import win32gui
    except ImportError:
        return False
    hwnd = win32gui.FindWindow(CLASS, None)
    if not hwnd:
        return False
    win32gui.PostMessage(hwnd, wm_recall(), 0, 0)
    return True
