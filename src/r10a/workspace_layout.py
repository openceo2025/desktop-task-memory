"""Geometry primitives for the status-first desktop workspace."""
import tkinter as tk
from tkinter import ttk


def wrap(label, margin=6):
    """Constrain a fill-x label to what is allocated, not the screen size."""
    label.configure(wraplength=320)

    def resize(event):
        available = max(120, event.width - margin)
        if int(label.cget('wraplength')) != available:
            label.configure(wraplength=available)

    label.bind('<Configure>', resize, add='+')
    return label


class Flow(tk.Frame):
    """A row of controls that naturally wraps (including high DPI)."""
    def __init__(self, parent, **options):
        super().__init__(parent, **options)
        self.controls = []
        self._signature = None
        self.bind('<Configure>', lambda event: self.fit(), add='+')

    def add(self, control):
        self.controls.append(control)
        control.grid(row=0, column=len(self.controls)-1, sticky='w', padx=(0, 6), pady=(0, 5))
        self.after_idle(self.fit)
        return control

    def clear(self):
        for item in self.controls:
            item.destroy()
        self.controls.clear()
        self._signature = None

    def fit(self):
        width = self.winfo_width()
        if width < 10:
            return
        dims = tuple(widget.winfo_reqwidth() for widget in self.controls)
        if self._signature == (width, dims):
            return
        self._signature = width, dims
        row, column, used = 0, 0, 0
        for widget, span in zip(self.controls, dims):
            if used and used + span + 6 > width:
                row, column, used = row+1, 0, 0
            widget.grid_configure(row=row, column=column)
            column += 1
            used += span + 6
        # Different rows can request different widths for the same column. A
        # vertical fall-back avoids controls outside the viewport in that case.
        widths = {}
        for widget, span in zip(self.controls, dims):
            col = int(widget.grid_info()['column'])
            widths[col] = max(widths.get(col, 0), span+6)
        if sum(widths.values()) > width:
            for index, widget in enumerate(self.controls):
                widget.grid_configure(row=index, column=0)
        for widget in self.controls:
            widget.configure(takefocus=True)


class Page(tk.Frame):
    """One route in the workspace. Every control remains reachable by scroll."""
    def __init__(self, parent, bg):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, width=1, height=1, highlightthickness=0, yscrollincrement=19)
        scroll = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        scroll.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.canvas.configure(yscrollcommand=scroll.set)
        self.body = tk.Frame(self.canvas, bg=bg, padx=15, pady=8)
        self.window = self.canvas.create_window(0, 0, anchor='nw', window=self.body)
        self.canvas.bind('<Configure>', self._fit)
        self.body.bind('<Configure>', self._fit)
        self.canvas.bind('<Prior>', lambda event: self._scroll(-1, 'pages'))
        self.canvas.bind('<Next>', lambda event: self._scroll(1, 'pages'))
        self.body.bind('<Prior>', lambda event: self._scroll(-1, 'pages'))
        self.body.bind('<Next>', lambda event: self._scroll(1, 'pages'))

    def _fit(self, event=None):
        width = self.canvas.winfo_width()
        if width < 2:
            return
        if int(self.canvas.itemcget(self.window, 'width').split('.')[0]) != width:
            self.canvas.itemconfigure(self.window, width=width)
        self.canvas.configure(scrollregion=(0, 0, width, self.body.winfo_reqheight()))

    def _scroll(self, amount, unit='units'):
        self.canvas.yview_scroll(amount, unit)
        return 'break'

    def belongs(self, widget):
        return isinstance(widget, tk.Misc) and (widget is self.canvas or str(widget).startswith(str(self.body)+'.'))

    def mousewheel(self, event):
        if not self.belongs(event.widget):
            return
        # These native interactive widgets should keep their own wheel input.
        if isinstance(event.widget, (tk.Text, ttk.Treeview, tk.Listbox, ttk.Combobox)) or (
                isinstance(event.widget, tk.Canvas) and event.widget is not self.canvas):
            return
        delta = -1 if event.num == 4 else 1 if event.num == 5 else -int(event.delta/120)
        if not delta and event.delta:
            delta = -1 if event.delta > 0 else 1
        if delta:
            return self._scroll(delta)

    def bring_focus(self, widget):
        if not self.belongs(widget) or widget is self.canvas or self.canvas.yview()==(0.,1.):
            return
        top = widget.winfo_rooty() - self.canvas.winfo_rooty()
        height = widget.winfo_height()
        viewport = self.canvas.winfo_height()
        position = self.canvas.canvasy(0)
        if top < 0:
            self.canvas.yview_moveto(max(0., (position+top-8)/max(1,self.body.winfo_reqheight())))
        elif top+height > viewport:
            self.canvas.yview_moveto(max(0., (position+top+min(height,viewport-18)-viewport+8)/
                                         max(1,self.body.winfo_reqheight())))
