"""Presentation-only extraction of old R10's transparent desktop companion.

Source: r10/src/r10/pet/app.py, stage.py, steplog.py and tray.py, 2026-10-15.
The original pixel drawing, white/green rounded bubbles, dimensions, typography,
layout and drag behaviour are preserved. No old Agent/Memory/model is started.
All methods that touch Tk must be called on its owner thread.
"""
from __future__ import annotations

import json
import queue
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from .. import teruteru_sprite as sprite
from . import win32

CHARACTER_NAME = "てるてる"
KEY = "#ff00fe"
SCALE, SIDE, DRAG = 5, 80, 6
FONT, SMALL = ("Yu Gothic UI", 10), ("Yu Gothic UI", 8)
INK, PAPER, EDGE = "#1f2328", "#ffffff", "#c9d1d9"
HEARD_PAPER, HEARD_EDGE = "#eaf6ee", "#9fd3ad"
NOTE, ACCENT = "#8b949e", "#1f6feb"


class PetView:
    def __init__(self, root, *, on_stop: Callable, on_submit: Callable | None = None,
                 on_click: Callable | None = None, on_correct: Callable | None = None,
                 on_show_main: Callable | None = None, quit_app: Callable | None = None, prefs_path=None,
                 tray=True, hidden_from_capture=True, recording_menu: Callable | None = None):
        self.root = root
        self.on_stop, self.on_submit = on_stop, on_submit
        self.on_click, self.on_correct, self.on_show_main = on_click, on_correct, on_show_main
        self.quit_app = quit_app
        # () -> [(label, action)]: recording items that depend on the current state.
        self.recording_menu = recording_menu
        self.recording = False
        self.prefs_path = Path(prefs_path) if prefs_path else None
        self.prefs = SimpleNamespace(x=-1, y=-1, save=self._save_position)
        if self.prefs_path:
            try:
                values = json.loads(self.prefs_path.read_text(encoding="utf-8"))
                self.prefs.x, self.prefs.y = int(values.get("x", -1)), int(values.get("y", -1))
            except (OSError, ValueError, TypeError):
                pass
        self.mood, self.tick, self.model, self.text = "idle", 0, "", ""
        self.hidden, self.closed, self.paused, self.busy = False, False, False, False
        self.debug_visible = not hidden_from_capture
        self._listening, self._mood_before = False, "idle"
        self.before_input, self.entry, self.teaching = 0, None, None
        self.sizes, self._photos, self._press = {}, {}, None
        self._dragging = False
        self._animation = self._pump_timer = None
        self._input_state = None
        self.inbox = queue.Queue()
        self.tray = None
        self.tray_error = None
        self._build()
        self.capturable = False
        if hidden_from_capture:
            self.capturable = all(win32.exclude_from_capture(w) for w in self.windows)
            if not self.capturable:
                self.close()
                raise RuntimeError("てるてるの表示を画面取得から除外できませんでした。")
        self._animate()
        self._pump()
        if tray:
            self._start_tray()

    @property
    def windows(self):
        return (self.body, self.bubble, self.heard, self.stage.win, self.steplog.win)

    @property
    def regions(self):
        if self.hidden or self.closed:
            return []
        result = []
        for w in (self.body, self.bubble, self.heard, self.steplog.win):
            if w is self.steplog.win:
                visible = self.steplog.visible
            else:
                visible = self.shown.get(w, False)
            if visible and float(w.attributes("-alpha")) > 0:
                result.append([w.winfo_x(), w.winfo_y(), w.winfo_width(), w.winfo_height()])
        return result

    @property
    def is_visible(self):
        return not self.hidden and not self.closed

    def post(self, callback):
        if not self.closed:
            self.inbox.put(callback)

    def _pump(self):
        if self.closed:
            return
        while True:
            try:
                callback = self.inbox.get_nowait()
            except queue.Empty:
                break
            callback()
        self._pump_timer = self.root.after(50, self._pump)

    def _save_position(self):
        if self.prefs_path:
            self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
            self.prefs_path.write_text(json.dumps({"x": self.prefs.x, "y": self.prefs.y}), encoding="utf-8")

    def _show(self, window):
        window.attributes("-alpha", 0.0 if self.hidden else 1.0)
        self.shown[window] = True

    def _hide(self, window):
        window.attributes("-alpha", 0.0)
        self.shown[window] = False
        if window is not self.body:
            window.geometry("+-4000+-4000")

    def say(self, mood, text="", *, buttons=(), entry=False, note="", picture=None):
        if self._listening:
            self._mood_before = mood
        else:
            self.mood = mood
        self.text = text
        if not text and not buttons and not entry:
            self.entry = None
            self._hide(self.bubble)
            self._layout()
            return
        head = f"{CHARACTER_NAME}・{self.model}" if self.model else CHARACTER_NAME
        if self.paused:
            head += "　⏸ 一時停止中"
        self.entry = self._paint(self.bubble, PAPER, EDGE, head, text, buttons=buttons,
                                 entry=entry, note=note, picture=picture)
        self._show(self.bubble)
        self._layout()
        if self.entry is not None:
            if not self.before_input:
                self.before_input = win32.foreground()
            win32.can_type(self.bubble, True)
            self.bubble.focus_force()
            self.entry.focus_set()
        else:
            win32.can_type(self.bubble, False)

    def hear(self, text, *, buttons=()):
        if not text:
            self._hide(self.heard)
            self._layout()
            return
        self._paint(self.heard, HEARD_PAPER, HEARD_EDGE, "あなた", text, buttons=buttons)
        self._show(self.heard)
        self._layout()

    def _dismiss_heard(self):
        if not self._listening:
            self.hear("")

    def typed_request(self):
        self.show()
        self.say("ask", "いまの仕事への一言をどうぞ" if self.busy else "何をしましょう？",
                 entry=True, buttons=(("送る", self._sent), ("やめる", self._cancel_entry)))

    def _sent(self):
        text = self.entry.get().strip() if self.entry is not None else ""
        if text:
            self._give_back_focus()
            self.hear(text)
            self.say("think", "聞きました。確認しています。")
            if self.on_submit:
                self.on_submit(text)

    def _cancel_entry(self):
        self._give_back_focus()
        self.say("idle", "")

    def _clicked(self):
        if self.on_click:
            self.on_click()
        else:
            self.typed_request()

    def object_to(self, step):
        if self.on_correct:
            self.on_correct(step)

    def set_steplog(self, on):
        self.steplog.show() if on else self.steplog.hide()
        self._layout()

    def _menu_items(self):
        from .tray import MenuItem
        items = [MenuItem(label, action) for label, action in
                 (self.recording_menu() if self.recording_menu else [])]
        items += [MenuItem("文字で頼む", self.typed_request),
                  MenuItem("右下に呼び戻す", self.recall),
                  MenuItem("表示する" if self.hidden else "隠す", self.toggle_hidden)]
        if self.on_show_main:
            items.append(MenuItem("記録画面", self.on_show_main))
        items.append(MenuItem("■ 止める", self.on_stop))
        if self.quit_app:
            items.append(MenuItem("アプリを終了", self.quit_app))
        return items

    def _menu(self, event):
        menu = tk.Menu(self.root, tearoff=False)
        for item in self._menu_items():
            menu.add_command(label=item.label, command=item.action)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _start_tray(self):
        try:
            import win32api, win32gui, win32con  # noqa: F401 - fail on Tk thread if absent
            from .tray import Tray, icon_file, MenuItem
            def menu():
                return [MenuItem(i.label, lambda action=i.action: self.post(action))
                        for i in self._menu_items()]
            folder = self.prefs_path.parent if self.prefs_path else None
            self.tray = Tray(icon_file(folder), on_toggle=lambda: self.post(self.toggle_hidden),
                             on_recall=lambda: self.post(self.recall), menu=menu)
            self.tray.start()
        except ImportError as exc:
            self.tray_error = str(exc)

    def toggle_hidden(self):
        self.show() if self.hidden else self.hide()

    def hide(self):
        if self.hidden:
            return
        self._spot = self.body.winfo_x(), self.body.winfo_y()
        self.hidden = True
        for window in (self.body, self.bubble, self.heard):
            window.attributes("-alpha", 0.0)
            window.geometry("+-4000+-4000")
        self._steplog_was_shown = self.steplog.visible
        self.steplog.hide()
        self.stage.clear()

    def show(self):
        if not self.hidden:
            return
        self.hidden = False
        x, y = getattr(self, "_spot", self._home())
        self.body.geometry(f"+{x}+{y}")
        for window in (self.body, self.bubble, self.heard):
            if self.shown.get(window):
                window.attributes("-alpha", 1.0)
        if getattr(self, "_steplog_was_shown", False):
            self.steplog.show()
        self._layout()

    def recall(self):
        self.show()
        x, y = self._home()
        self.body.geometry(f"+{x}+{y}")
        self._layout()

    def show_look(self, image, focus=None, note="", *, buttons=()):
        self.restore_input()
        self.stage.area(focus, note if focus else "")
        if focus is None:
            self.stage.clear("plan")
        picture = None
        if image is not None:
            from PIL import ImageDraw
            picture = image.convert("RGB")
            picture.thumbnail((280, 158))
            if focus:
                scale = picture.width / image.width
                ImageDraw.Draw(picture).rectangle(tuple(v * scale for v in focus),
                                                  outline="#e5484d", width=2)
        self.say("think", note, picture=picture, buttons=buttons)

    def show_memory(self,proposal,*,buttons=()):
        """Historical target marks stay in the picture, never on today's desktop."""
        from PIL import Image,ImageDraw
        self.restore_input();self.stage.clear();self.busy=True;self.paused=False
        if proposal.get('no_candidates'):
            self.say('ask','別の候補が見つかりませんでした。\n依頼: '+proposal['goal']+
                     '\n候補を切り替えた操作は避けています。画面を表示して探し直すか、次の操作を実演してください。',buttons=buttons)
            return
        if proposal.get('teaching'):
            self.say('think','次の操作を教えてください。\n依頼: '+proposal['goal']+
                     '\n普段の画面で次に必要なクリックやキー操作を実演してください。'+
                     '\nデスクトップ操作は待機しています。'+
                     '\n終わったら「実演を終えて続ける」を押してください。'+
                     ('\n'+proposal['teaching_notice'] if proposal.get('teaching_notice') else ''),buttons=buttons)
            return
        with Image.open(proposal['image_path']) as source:picture=source.convert('RGB')
        picture.thumbnail((420,236))
        with Image.open(proposal['image_path']) as source:scale=picture.width/source.width
        drawing=ImageDraw.Draw(picture)
        rect=proposal.get('focus')
        if rect:
            x,y,w,h=rect
            drawing.rectangle((x*scale,y*scale,(x+w)*scale,(y+h)*scale),outline='#1f6feb',width=2)
        point=proposal.get('point')
        if point:
            x,y=(v*scale for v in point);r=7
            drawing.ellipse((x-r,y-r,x+r,y+r),outline='#e5484d',width=2)
            drawing.line((x-r-3,y,x+r+3,y),fill='#e5484d',width=1)
            drawing.line((x,y-r-3,x,y+r+3),fill='#e5484d',width=1)
        text=(proposal.get('previous_result','')+'\n' if proposal.get('previous_result') else '')
        names={'click_left':'左クリック','click_right':'右クリック','double_click':'ダブルクリック',
               'scroll':'スクロール','key_chord':'キー操作','type_text':'文字入力','drag':'ドラッグ'}
        action=names.get(proposal['primitive'],proposal['primitive'])
        label=proposal['label'].replace(proposal['primitive'],action)
        text+='覚えている画面の候補です。\n'+label+'\n操作: '+action
        if proposal.get('relevance_checked'):
            text+='\n依頼との関連性を確認しました。'
            text+='\n現在画面に似た対象があります。実行前に再照合します。' if proposal.get('target_visible') else '\n現在画面での位置は未確認です。'
        args=proposal.get('args') or {}
        if proposal['primitive']=='type_text':text+='\n入力: '+str(args.get('text',''))[:120]
        elif proposal['primitive']=='key_chord':text+='\nキー: '+str(args.get('keys',''))[:120]
        text+='\n'+(proposal.get('reason') or 'この一手を実行しますか？')
        self.say('ask',text,picture=picture,buttons=buttons,
                 note=f'意味の近さ {proposal["score"]:.3f}（成功確率ではありません）\n画像内の青枠・赤印は記憶した位置です。実行前に現在画面を照合します。')

    def preview(self, plan, *, buttons=()):
        self.restore_input()
        self.show()
        self.stage.clear("area")
        self.stage.plan(plan)
        text = "次: " + plan.line
        if plan.why:
            text += "\n（" + plan.why + "）"
        self.say("act", text, buttons=buttons)
        self.root.update_idletasks()
        if plan.point is not None:
            self._keep_clear(plan.point)
        self.root.update_idletasks()
        return True

    def prepare_input(self,point=None):
        """Keep visible; move clear of the actual target before fresh capture."""
        if self._input_state is None:
            self._input_state = ({w: (self.shown.get(w, False), w.geometry())
                                  for w in (self.body, self.bubble, self.heard)}, self.steplog.visible)
        self.stage.hide_for_input()
        if point is not None:
            self._keep_clear(tuple(point));self.root.update_idletasks()
            x,y=point
            if any(left<=x<left+width and top<=y<top+height for left,top,width,height in self.regions):return False
        self._give_back_focus()
        self.root.update_idletasks()
        return True

    def restore_input(self):
        if self._input_state is None:
            return
        self._input_state = None
        for w in (self.body,self.bubble,self.heard,self.steplog.win):win32.no_taskbar(w)

    def record(self, step):
        self.restore_input()
        self.steplog.put(step)
        self.steplog.show()
        self._layout()

    def close(self):
        if self.closed:
            return
        self.closed = True
        for job in (self._animation, self._pump_timer):
            if job:
                self.root.after_cancel(job)
        if self.tray:
            self.tray.stop()
        for w in self.windows:
            w.destroy()


    def _floating(self) -> tk.Toplevel:
        window = tk.Toplevel(self.root)
        window.attributes('-toolwindow',True)
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.attributes("-transparentcolor", KEY)
        window.configure(bg=KEY)
        return window

    def _build(self) -> None:
        body = self._floating()
        canvas = tk.Canvas(body, width=SIDE, height=SIDE + SCALE, bg=KEY,
                           highlightthickness=0, cursor="hand2")
        canvas.pack()
        canvas.bind("<ButtonPress-1>", self._pressed)
        canvas.bind("<B1-Motion>", self._moved)
        canvas.bind("<ButtonRelease-1>", self._released)
        canvas.bind("<Button-3>", self._menu)
        self.body, self.canvas = body, canvas
        x, y = self.prefs.x, self.prefs.y
        left, top, right, bottom = win32.virtual_screen()
        # 前に置いた場所が、いまのどのモニタからも外れていたら（モニタを外した、など）
        # 右下に戻す。外れたまま出すと、どこにもいないペットになる。
        if x < 0 or y < 0 or not (left <= x <= right - SIDE and top <= y <= bottom - SIDE):
            x, y = self._home()
        body.geometry(f"+{x}+{y}")
        win32.no_taskbar(body)
        self.shown: dict[tk.Toplevel, bool] = {body: True}

        # 吹き出し（ペットの言葉・あなたの言葉）と印は**消さずに透明にする**。消した
        # ものを出し直すと（deiconify）Windows はその窓に入力の行き先を移し、R10 が
        # 打つ文字が吹き出しに入る。
        self.bubble = self._floating()
        self.heard = self._floating()
        self.heard.bind("<Button-1>", lambda _e: self._dismiss_heard())
        for window in (self.bubble, self.heard):
            window.geometry("1x1+0+0")
            window.update_idletasks()
            win32.no_taskbar(window)
            self.shown[window] = True
            self._hide(window)

        # 画面全体に重ねる透明な板（一手の形・見ている範囲を描く）と、一手の記録帳
        from .stage import Stage
        from .steplog import StepLog

        self.stage = Stage(self.root, hidden_from_capture=not self.debug_visible)
        self.steplog = StepLog(self.root, on_object=self.object_to,
                               on_close=lambda: self.set_steplog(False),
                               hidden_from_capture=not self.debug_visible)

    def _animate(self) -> None:
        if self.closed:
            return
        self.tick += 1
        rows, bob = sprite.frame(self.mood, self.tick)
        light = sprite.light(self.mood, self.tick)
        c = self.canvas
        c.delete("all")
        top = SCALE - bob * SCALE
        for r, row in enumerate(rows):
            for col, mark in enumerate(row):
                if mark == ".":
                    continue
                colour = light if mark == "L" else sprite.PALETTE.get(mark, "#000")
                x, y = col * SCALE, top + r * SCALE
                c.create_rectangle(x, y, x + SCALE, y + SCALE, fill=colour, width=0)
        if self.mood == "sleep":
            c.create_text(SIDE - 10, 10 + (self.tick % 3) * 2, text="z", fill="#a78bfa",
                          font=("Consolas", 10, "bold"))
        if self.recording:
            # Recording mark: a red dot at the top right, like a camera's.
            c.create_oval(SIDE - 15, 3, SIDE - 3, 15, fill="#e5484d", outline=PAPER, width=2,
                          tags="recording")
        self._animation = self.root.after(250, self._animate)

    def _paint(self, window: tk.Toplevel, paper: str, edge: str, head: str, text: str, *,
               buttons=(), entry: bool = False, note: str = "",
               picture=None) -> tk.Entry | None:
        """角の丸い吹き出しを描く。打つ欄を作ったら、それを返す。"""
        for child in window.winfo_children():
            child.destroy()
        canvas = tk.Canvas(window, bg=KEY, highlightthickness=0)
        canvas.pack()
        inner = tk.Frame(canvas, bg=paper)
        tk.Label(inner, text=head, bg=paper, fg=NOTE, font=SMALL).pack(anchor="w")
        if text:self._selectable_text(inner,window,text,paper,INK,FONT,300)
        if picture is not None:
            try:
                from PIL import ImageTk

                photo = ImageTk.PhotoImage(picture, master=self.root)
                self._photos[window] = photo  # 持っていないと Tk の絵は消える
                tk.Label(inner, image=photo, bg=paper, bd=1, relief="solid").pack(
                    anchor="w", pady=(4, 0))
            except Exception:  # noqa: BLE001 - 絵が出せなくても吹き出しは出す
                pass
        box = None
        if entry:
            box = tk.Entry(inner, font=FONT, width=34, relief="solid", bd=1)
            box.pack(fill="x", pady=(6, 2))
            box.bind("<Return>", lambda _e: self._sent())
            box.bind("<Escape>", lambda _e: self._cancel_entry())
        if buttons or note:
            row = tk.Frame(inner, bg=paper)
            row.pack(fill="x", pady=(6, 0))
            if note:
                self._selectable_text(row,window,note,paper,NOTE,SMALL,400)
            actions=tk.Frame(row,bg=paper);actions.pack(fill='x')
            for index,(label, action) in enumerate(buttons):
                tk.Button(actions, text=label, font=FONT, relief="flat", bg="#eef2f7",
                          activebackground="#dbe4f0", padx=8, pady=1, cursor="hand2",
                          command=action).grid(row=index//2,column=index%2,padx=2,pady=2,sticky='ew')
        inner.update_idletasks()
        w, h = inner.winfo_reqwidth() + 24, inner.winfo_reqheight() + 18
        canvas.configure(width=w, height=h)
        _rounded(canvas, 1, 1, w - 2, h - 2, 12, fill=paper, outline=edge)
        canvas.create_window(12, 9, window=inner, anchor="nw")
        self.sizes[window] = (w, h)
        return box

    def _selectable_text(self,parent,window,text,paper,colour,font,pixels):
        from tkinter import font as tkfont
        from math import ceil
        metrics=tkfont.Font(root=self.root,font=font)
        columns=max(20,round(pixels/max(1,metrics.measure('0'))))
        lines=sum(max(1,ceil(metrics.measure(line)/pixels)) for line in text.split('\n'))
        widget=tk.Text(parent,bg=paper,fg=colour,font=font,width=columns,height=min(16,lines),
                       wrap='word',relief='flat',bd=0,highlightthickness=0,exportselection=False,
                       cursor='xterm',selectbackground='#bddbff',selectforeground=INK)
        widget.insert('1.0',text);widget.configure(state='disabled');widget.pack(anchor='w',fill='x')
        def focus(event):
            if not self.before_input:self.before_input=win32.foreground()
            win32.can_type(window,True);window.focus_force();widget.focus_set()
        def copy_text(all_text=False):
            try:value=widget.get('1.0','end-1c') if all_text else widget.get('sel.first','sel.last')
            except tk.TclError:return 'break'
            self.root.clipboard_clear();self.root.clipboard_append(value)
            return 'break'
        widget.bind('<Button-1>',focus)
        widget.bind('<Control-c>',lambda event:copy_text())
        widget.bind('<Control-C>',lambda event:copy_text())
        widget.bind('<Control-a>',lambda event:(widget.tag_add('sel','1.0','end-1c'),'break')[-1])
        menu=tk.Menu(widget,tearoff=False)
        menu.add_command(label='選択部分をコピー',command=copy_text)
        menu.add_command(label='全文をコピー',command=lambda:copy_text(True))
        def popup(event):
            try:menu.tk_popup(event.x_root,event.y_root)
            finally:menu.grab_release()
        widget.bind('<Button-3>',popup)
        return widget

    def _layout(self) -> None:
        """ペットの上に、ペットの吹き出し、その上にあなたの吹き出しを積む。

        上に場所が無ければ（ペットを画面の上のほうに置いたとき）、下に積む。
        """
        stack = [w for w in (self.bubble, self.heard) if self.shown.get(w)]
        if self.hidden:
            return
        self._place_steplog(stack)
        if not stack:
            return
        bx, by = self.body.winfo_x(), self.body.winfo_y()
        left, top, right, bottom = win32.work_area()
        need = sum(self.sizes[w][1] + 6 for w in stack)
        above = by - need > top
        y = by - 4 if above else by + SIDE + 8
        for window in stack:
            w, h = self.sizes[window]
            x = min(max(left + 4, bx + SIDE - w), right - w - 4)
            if above:
                y -= h
                window.geometry(f"{w}x{h}+{x}+{y}")
                y -= 6
            else:
                window.geometry(f"{w}x{h}+{x}+{y}")
                y += h + 6

    def _place_steplog(self, stack) -> None:
        """一手の記録帳は、ペットと吹き出しの左に、下をペットに揃えて置く（吹き出しを隠さない）。"""
        if not self.steplog.visible:
            return
        bx, by = self.body.winfo_x(), self.body.winfo_y()
        left, _top, right, _bottom = win32.work_area()
        edge = bx
        for window in stack:
            w, _h = self.sizes[window]
            edge = min(edge, min(max(left + 4, bx + SIDE - w), right - w - 4))
        self.steplog.place(edge - 8, by + SIDE)

    def _home(self) -> tuple[int, int]:
        left, top, right, bottom = win32.work_area()
        return right - SIDE - 24, bottom - SIDE - 16

    def _pressed(self, event) -> None:
        self._press = (event.x_root, event.y_root)
        self._dragging = False
        self._origin = (self.body.winfo_x(), self.body.winfo_y())

    def _moved(self, event) -> None:
        if not self._press:
            return
        x0, y0 = self._press
        dx, dy = event.x_root - x0, event.y_root - y0
        if not self._dragging and abs(dx) + abs(dy) < DRAG:
            return
        self._dragging = True
        ox, oy = self._origin
        self.body.geometry(f"+{ox + dx}+{oy + dy}")
        self._layout()

    def _released(self, _event) -> None:
        press, self._press = self._press, None
        if self._dragging:
            self._dragging = False
            self.prefs.x, self.prefs.y = self.body.winfo_x(), self.body.winfo_y()
            self.prefs.save()
            return
        if press is not None:
            self._clicked()

    def _give_back_focus(self) -> None:
        win32.can_type(self.bubble, False)
        hwnd, self.before_input = self.before_input, 0
        win32.bring(hwnd)

    def _keep_clear(self, point: tuple[int, int]) -> None:
        """押す場所にペットや吹き出し・記録帳が重なっていたら、反対の隅へ逃げる。"""
        x, y = point
        windows = [self.body, self.bubble, self.heard]
        if self.steplog.visible:
            windows.append(self.steplog.win)
        for w in windows:
            if w is not self.steplog.win and not self.shown.get(w):
                continue
            if w.winfo_x() - 8 <= x <= w.winfo_x() + w.winfo_width() + 8 and \
               w.winfo_y() - 8 <= y <= w.winfo_y() + w.winfo_height() + 8:
                left, top, right, bottom = win32.work_area()
                bx = left + 24 if self.body.winfo_x() > (left + right) // 2 else right - SIDE - 24
                self.body.geometry(f"+{bx}+{bottom - SIDE - 16}")
                self.body.update_idletasks()
                self._layout()
                return

def _rounded(canvas, x1, y1, x2, y2, r, **kw):
    points = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
              x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    canvas.create_polygon(points, smooth=True, **kw)
