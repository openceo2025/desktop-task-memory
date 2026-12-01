"""Persistent execution companion. Sprite frames are preserved from old R10."""
import ctypes
import os
import time
import tkinter as tk
from tkinter import ttk
from . import teruteru_sprite as sprite

PHASES={'retrieving':('記憶を探しています','think'),'planning':('経路を確認しています','think'),
        'targeting':('操作する場所を見ています','think'),'approval':('操作の確認をお願いします','ask'),
        'acting':('操作しています','act'),'verifying':('結果を確かめています','think')}

def presentation(execution,pending=None):
    state=execution.get('state','running')
    if state!='running':
        title,mood={'completed':('完了しました','happy'),'stopped':('停止しました','idle'),
                    'paused':('ここで止まっています','oops'),'unresolved':('記録が足りません','ask')}.get(state,('確認が必要です','oops'))
    else:title,mood=PHASES.get('approval' if pending else execution.get('phase'),('依頼を受け付けました','think'))
    return {'title':title,'mood':mood,'message':execution.get('message','現在の画面と記録を確認しています。'),
            'active':state=='running','approval':bool(pending and state=='running')}

class ExecutionOverlay:
    def __init__(self,root,stop,approve,show_main):
        self.root=root;self.stop=stop;self.approve=approve;self.show_main=show_main
        self.window=None;self.timer=None;self.tick=0;self.mood='think'
        self.region=None
        self.current={};self.last_id=None;self.dismissed=None;self.waiting=False;self.previous_id=None

    def _create(self):
        if self.window:return
        w=tk.Toplevel(self.root);w.withdraw();w.overrideredirect(True);w.attributes('-topmost',True)
        w.configure(bg='#172331',highlightbackground='#385066',highlightthickness=1)
        self.window=w
        style=ttk.Style(self.root)
        style.configure('Teruteru.TButton',background='#293e52',foreground='#edf2f7',padding=(8,6),font=('Yu Gothic UI',9))
        style.map('Teruteru.TButton',background=[('active','#365069')])
        style.configure('TeruteruPrimary.TButton',background='#73e1c2',foreground='#101720',padding=(8,6),font=('Yu Gothic UI',9,'bold'))
        style.map('TeruteruPrimary.TButton',background=[('active','#a3ecd7')])
        style.configure('TeruteruStop.TButton',background='#713e48',foreground='#fff1f3',padding=(8,6),font=('Yu Gothic UI',9))
        style.map('TeruteruStop.TButton',background=[('active','#975463'),('!disabled','#713e48')],
                  foreground=[('!disabled','#fff1f3')])
        style.configure('Teruteru.Horizontal.TProgressbar',background='#73e1c2',troughcolor='#263b4e',thickness=4,borderwidth=0)
        top=tk.Frame(w,bg='#172331');top.pack(fill='x',padx=14,pady=(12,6))
        self.canvas=tk.Canvas(top,width=80,height=85,bg='#172331',highlightthickness=0)
        self.canvas.pack(side='left',padx=(0,12))
        headings=tk.Frame(top,bg='#172331');headings.pack(side='left',fill='both',expand=True)
        tk.Label(headings,text='てるてる',bg='#172331',fg='#9eafbf',font=('Yu Gothic UI',10)).pack(anchor='w')
        self.title=tk.Label(headings,bg='#172331',fg='#f1f5f9',font=('Yu Gothic UI',12,'bold'),wraplength=230,justify='left')
        self.title.pack(anchor='w',pady=(4,0))
        self.goal=tk.Label(w,bg='#172331',fg='#a6bacd',font=('Yu Gothic UI',10),wraplength=310,justify='left')
        self.goal.pack(fill='x',padx=14)
        self.message=tk.Label(w,bg='#172331',fg='#edf2f7',font=('Yu Gothic UI',10),wraplength=310,justify='left')
        self.message.pack(fill='x',padx=14,pady=(8,6))
        self.progress=ttk.Progressbar(w,mode='indeterminate',style='Teruteru.Horizontal.TProgressbar');self.progress.pack(fill='x',padx=14,pady=4)
        self.metrics=tk.Label(w,bg='#172331',fg='#a6bacd',font=('Yu Gothic UI',9));self.metrics.pack(anchor='w',padx=14)
        self.controls=tk.Frame(w,bg='#172331');self.controls.pack(fill='x',padx=14,pady=12)
        self.yes=ttk.Button(self.controls,text='この操作を実行',command=self.approve,style='TeruteruPrimary.TButton')
        self.stop_button=ttk.Button(self.controls,text='停止',command=self.stop,style='TeruteruStop.TButton')
        self.stop_button.pack(side='right')
        ttk.Button(self.controls,text='記録画面',command=self.show_main,style='Teruteru.TButton').pack(side='left')
        self.dismiss=ttk.Button(self.controls,text='閉じる',command=self.hide,style='Teruteru.TButton')
        w.update_idletasks()
        self._position()
        if os.name=='nt':
            u=ctypes.windll.user32
            u.GetParent.argtypes=[ctypes.c_void_p];u.GetParent.restype=ctypes.c_void_p
            hwnd=u.GetParent(w.winfo_id()) or w.winfo_id()
            get=getattr(u,'GetWindowLongPtrW',u.GetWindowLongW);put=getattr(u,'SetWindowLongPtrW',u.SetWindowLongW)
            get.argtypes=[ctypes.c_void_p,ctypes.c_int];get.restype=ctypes.c_ssize_t
            put.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_ssize_t];put.restype=ctypes.c_ssize_t
            put(hwnd,-20,get(hwnd,-20)|0x80|0x08000000) # tool window, no activation
            u.SetWindowDisplayAffinity.argtypes=[ctypes.c_void_p,ctypes.c_uint]
            if not u.SetWindowDisplayAffinity(hwnd,0x11):
                w.destroy();self.window=None
                raise RuntimeError('実行パネルを画面取得から除外できませんでした。')
        self._animate()

    def _position(self,target=None):
        sw,sh=self.root.winfo_screenwidth(),self.root.winfo_screenheight()
        x,y=max(0,sw-364),20
        if target and x-30<=target[0]<=x+350 and y-30<=target[1]<=y+370:
            y=max(0,sh-410)
            if x-30<=target[0]<=x+350 and y-30<=target[1]<=y+370:x=20
        self.window.geometry(f'344x360+{x}+{y}')
        self.region=[x,y,344,360]

    def begin(self,goal,previous_id=None):
        self._create();self.dismissed=None;self.previous_id=previous_id;self.waiting=True
        self.current={'goal':goal,'phase':'retrieving','state':'running','message':'依頼を受け付けました。記憶を確認しています。',
                      'started_at':time.monotonic(),'actions':0}
        self._render(None);self.window.deiconify()

    def update(self,snapshot):
        execution=snapshot.get('execution') or {}
        if not execution:return
        if self.waiting and execution.get('id')==self.previous_id:return
        self.waiting=False
        if execution.get('id')==self.dismissed:return
        self._create();self.current=execution;self.last_id=execution.get('id')
        self._position(snapshot.get('target'))
        self._render(snapshot.get('pending'))
        self.window.deiconify()

    def rejected(self,message):
        self.waiting=False
        self.current.update(state='paused',phase='result',message=message)
        self._render(None)

    def cancel_pending(self):
        if not self.waiting:return
        self.waiting=False;self.dismissed=self.previous_id
        self.current.update(state='stopped',phase='result',message='停止しました。操作は開始していません。',
            elapsed_seconds=max(0,time.monotonic()-self.current.get('started_at',time.monotonic())))
        self._render(None)

    def _render(self,pending):
        view=presentation(self.current,pending);self.mood=view['mood']
        self.title.configure(text=view['title'])
        goal=self.current.get('goal','');self.goal.configure(text=goal if len(goal)<=90 else goal[:87]+'…')
        message=(pending.get('message') if pending else None) or view['message']
        self.message.configure(text=message if len(message)<=160 else message[:157]+'…')
        self.yes.pack_forget();self.dismiss.pack_forget();self.stop_button.pack_forget()
        if view['approval']:self.yes.pack(side='right',padx=6)
        if view['active']:
            self.progress.configure(mode='indeterminate')
            self.stop_button.pack(side='right');self.progress.start(15)
        else:
            self.progress.stop();self.progress.configure(mode='determinate',maximum=1,value=int(self.current.get('state')=='completed'))
            self.dismiss.pack(side='right')
        elapsed=self.current.get('elapsed_seconds',time.monotonic()-self.current.get('started_at',time.monotonic()))
        self.metrics.configure(text=f"{self.current.get('actions',0)}操作 · {max(0,int(elapsed))}秒")

    def _animate(self):
        if not self.window:return
        self.tick+=1;rows,bob=sprite.frame(self.mood,self.tick);light=sprite.light(self.mood,self.tick)
        self.canvas.delete('all');scale=5;top=scale-bob*scale
        for row,line in enumerate(rows):
            for column,mark in enumerate(line):
                if mark!='.':
                    colour=light if mark=='L' else sprite.PALETTE.get(mark,'#000')
                    x,y=column*scale,top+row*scale
                    self.canvas.create_rectangle(x,y,x+scale,y+scale,fill=colour,width=0)
        self.timer=self.root.after(250,self._animate)

    def hide(self):
        self.dismissed=self.last_id
        self.region=None
        if self.window:self.window.withdraw()

    def close(self):
        self.region=None
        if self.timer:self.root.after_cancel(self.timer);self.timer=None
        if self.window:self.window.destroy();self.window=None
