"""Physical workflow benchmark on an owned disposable UI, never a browser.

Training is one ordinary input sequence with real pixels and timestamps.
Widget state is an independent test oracle, not an input to inference/runtime.
This does not establish success on Codex/Claude or replace that benchmark.
"""
from pathlib import Path
import argparse,ctypes,json,queue,sys,threading,time,tkinter as tk
from ctypes import wintypes as W
from dataclasses import asdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r10a.native import NativeDriver,RawEvent,dpi_aware
from r10a.observation import ObservationService,Action
from r10a.grounding import Grounder,WindowsOCR
from r10a.passive import PassiveMemory
from r10a.runtime import GraphMachine
from r10a.schema import Primitive,new_id
from r10a.store import Store
from r10a.model import LocalModelServer,LocalSelector

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
p.add_argument('--keyboard',action='store_true');p.add_argument('--business',action='store_true')
p.add_argument('--knowledge',action='store_true',help='Consume versioned consolidated procedures')
p.add_argument('--presentation',action='store_true',help='Exercise Teruteru preview acknowledgements')
p.add_argument('--manual-start',action='store_true');args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True);dpi_aware()
app=tk.Tk();app.title('Desktop Task Memory - disposable workflow benchmark');app.overrideredirect(not args.manual_start)
app.geometry('1000x640+60+60');app.attributes('-topmost',True)
canvas=tk.Canvas(app,width=1000,height=640,highlightthickness=0,bg='white');canvas.pack(fill='both',expand=True)
order=['duplicate','other','target'];active='target';usage=False;held=None
def draw():
    canvas.delete('all');canvas.create_rectangle(0,0,1000,44,fill='#6699aa',outline='')
    for i,item in enumerate(order):
        x=25+i*215
        canvas.create_rectangle(x,5,x+205,40,fill='white' if item==active else '#6699aa',outline='')
        canvas.create_oval(x+8,15,x+18,25,fill='#183145',outline='')
        canvas.create_text(x+25,20,text='AgentBoard' if item!='other' else 'Other work',anchor='w',font=('Segoe UI',11),fill='#111111')
    canvas.create_text(85,60,text='fixture.example/panel',anchor='w',font=('Segoe UI',12),fill='#111111')
    canvas.create_text(70,355,text='Usage',anchor='w',font=('Segoe UI',14),fill='#111111')
    if usage:canvas.create_text(440,110,text='Usage',anchor='w',font=('Segoe UI',14),fill='#111111')
    canvas.create_text(35,600,text='R10 owned test window — no browser or account is operated',anchor='w',font=('Segoe UI',11),fill='#445566')
def down(e):
    global held,usage
    if 5<e.y<44:held=order[min(2,max(0,(e.x-25)//215))]
    if 55<e.x<145 and 335<e.y<375:usage=True;draw()
def up(e):
    global held
    if held=='target' and 5<e.y<44 and e.x<230:
        order.remove('target');order.insert(0,'target');draw()
    held=None
canvas.bind('<ButtonPress-1>',down);canvas.bind('<ButtonRelease-1>',up);draw()
def key_to_first(e):
    order.remove('target');order.insert(0,'target');draw()
app.bind('<Control-Shift-Home>',key_to_first)
calls=queue.Queue();report={'scope':'owned native Tk fixture only','trials':[],'browser_input_performed':False}
trial_cancel=threading.Event()
app.bind('<F12>',lambda event:trial_cancel.set())
pet=None
if args.presentation:
    from r10a.pet_adapter import PetAdapter
    pet=PetAdapter(app,trial_cancel.set,lambda:None,lambda:None,tray=False)
def pump():
    while True:
        try:fn,out=calls.get_nowait()
        except queue.Empty:break
        try:out.put((True,fn()))
        except BaseException as exc:out.put((False,exc))
    app.after(10,pump)
def ui(fn):
    out=queue.Queue();calls.put((fn,out));ok,value=out.get(timeout=10)
    if not ok:raise value
    return value
user=ctypes.windll.user32;user.GetForegroundWindow.restype=W.HWND
user.GetAncestor.argtypes=[W.HWND,W.UINT];user.GetAncestor.restype=W.HWND

class Driver(NativeDriver):
    def __init__(self):super().__init__();self.actions=[]
    def guard(self):
        if user.GetForegroundWindow()!=hwnd:raise RuntimeError('Owned fixture lost foreground; no input sent')
    def capture(self):self.guard();return super().capture()
    def window_rect(self):self.guard();return super().window_rect()
    def execute(self,primitive,values,cancel):
        self.guard();window=self.window_rect()
        for key in ('target','start','end'):
            if key in values:
                x,y=values[key]
                if not window[0]<=x<window[0]+window[2] or not window[1]<=y<window[1]+window[3]:raise RuntimeError('Outside owned fixture')
        self.actions.append({'primitive':primitive.value,'args':values})
        super().execute(primitive,values,cancel);cancel.wait(.08)

def reset(index,shown,x,y):
    global order,usage,held
    order=['duplicate','other'];order.insert(index,'target');usage=shown;held=None
    app.geometry(f'1000x640+{x}+{y}');draw();app.focus_force()

def worker():
    store=Store(args.output/'memory.sqlite3');driver=Driver();cancel=trial_cancel;knowledge=None
    recorder=ObservationService(store,driver,lambda:True);memory=None;business=None;server=LocalModelServer(args.output/'model')
    try:
        window=driver.window_rect();wx,wy,ww,wh=window
        training=[('click_left',{'target':[wx+90,wy+355]}),
                  ('move',{'target':[wx+95,wy+310],'duration':.1}),
                  ('mouse_down',{'button':'left','target':[wx+520,wy+20]}),
                  ('move',{'target':[wx+310,wy+20],'duration':.2}),
                  ('move',{'target':[wx+100,wy+20],'duration':.2}),
                  ('mouse_up',{'button':'left','target':[wx+100,wy+20]})]
        if args.keyboard:training=training[:1]+[('key_chord',{'keys':['ctrl','shift','home']})]
        for primitive,values in training:
            # Save acquisition times before and after real input, not ingestion.
            before=driver.capture();captured=time.monotonic();started=time.monotonic()
            driver.execute(Primitive(primitive),values,cancel);ended=time.monotonic()
            cancel.wait(.15);after=driver.capture();after_captured=time.monotonic()
            recorder.ingest(Action(primitive,values,[RawEvent('fixture',ended,injected=True,
                window_rect=(wx,wy,wx+ww,wy+wh))],started),before,after,capture_source='actual_native_fixture',before_captured_at=captured,after_captured_at=after_captured)
        ocr=WindowsOCR();grounder=Grounder(ocr=ocr);memory=PassiveMemory(store,args.output/'passive.sqlite3',ocr,grounder)
        goals,diagnostics=memory.goals(memory.observations(),lambda:None)
        report['inferred_workflows']=[g for g in goals if g.get('kind')]
        if len(report['inferred_workflows'])!=1:raise RuntimeError('Training did not independently yield one full workflow: '+json.dumps(diagnostics))
        status=server.start();selector=LocalSelector(status['url'])
        if args.business or args.knowledge:
            from r10a.business import BusinessMemory,BusinessExecutor
            business=BusinessMemory(memory,args.output/'business.sqlite3')
            if args.knowledge:
                from r10a.knowledge_store import KnowledgeStore
                from r10a.consolidation import Consolidator
                knowledge=KnowledgeStore(args.output/'knowledge.sqlite3')
                business.knowledge_store=knowledge
                business.refresh(source_only=True)
                report['consolidation']=Consolidator(store,knowledge,grounder=grounder).run(tasks=business.tasks)
                report['knowledge_consumption']=business.refresh()
        print(json.dumps({'ready':True,'owned_model':status.get('owned'),'training_primitives':len(training)}),flush=True)
        query='fixture.example のUsageを表示して、そのタブを一番左へ移動する'
        for index,shown,x,y in ((2,False,60,60),(1,False,220,130),(2,True,60,60),(1,True,220,130),(0,False,60,60),(0,True,220,130)):
            ui(lambda i=index,s=shown,x=x,y=y:reset(i,s,x,y));cancel.wait(.2)
            driver.actions.clear();started=time.perf_counter();image=driver.capture();window=driver.window_rect();session=new_id()
            image.save(args.output/(session+'-before.png'))
            def active():
                if cancel.is_set():raise InterruptedError('F12/停止で中断しました。')
            def present(kind,payload,check,*,cleanup=False):
                def display():
                    if kind=='preview':return pet.preview(payload)
                    if kind in ('prepare_input','prepare_capture'):return pet.prepare_input()
                    if kind=='restore':return pet.restore_input()
                    if kind=='record_step':return pet.record_step(payload)
                    if kind=='look':return pet.show_look(payload['image_path'],payload.get('focus'),payload.get('note',''))
                result=ui(display)
                if result is False:raise RuntimeError('Teruteru display acknowledgement failed')
                if not cleanup:check()
                return True
            if pet:ui(lambda:pet.begin(query))
            machine=GraphMachine(store,driver,grounder,selector,approval_mode=lambda:False,
                                 allowed=lambda:not cancel.is_set(),presentation=present if pet else None)
            if business:
                plan=business.select(query,selector)
                business_result=BusinessExecutor(business,machine).run(plan,session,active) if plan.state=='ready' else {'state':'unresolved','reason':plan.reason}
                state=business_result['state']
            else:
                plan=memory.plan(query,image,selector,window_rect=window)
                state=machine.run(plan.nodes[0].id,query,session_id=session,route=plan) if plan.state=='ready' else 'unresolved'
            oracle=ui(lambda:{'target_first':order[0]=='target','usage_visible':usage,'mouse_released':held is None})
            events=list(reversed(store.list_events(limit=10000,session_id=session)))
            finished=next((e['payload'] for e in reversed(events) if e['kind']=='finished'),{})
            if business:finished={'goal_verified':state=='completed'}
            result={'start_tab_index':index,'start_usage_visible':shown,'window_position':[x,y],'state':state,
                'elapsed_seconds':time.perf_counter()-started,'goal_verified':finished.get('goal_verified',False),
                'oracle':oracle,'actions':list(driver.actions),'confirmations':sum(e['kind'] in ('need_help','approval_requested') for e in events),
                'confirmed_wrong_operations':None,'wrong_operations_note':'Not inferred from the absence of feedback',
                'success':finished.get('goal_verified',False) and all(oracle.values()),'plan':plan.to_dict(),'events':events}
            if business:result['business_result']=business_result
            driver.capture().save(args.output/(session+'-after.png'));report['trials'].append(result)
            print(json.dumps({k:result[k] for k in ('start_tab_index','start_usage_visible','state','success','elapsed_seconds','confirmations')},ensure_ascii=False),flush=True)
        report['success_count']=sum(t['success'] for t in report['trials']);report['trial_count']=len(report['trials'])
    except BaseException as exc:
        report['error']=str(exc);print(json.dumps({'error':str(exc)},ensure_ascii=False),flush=True)
    finally:
        driver.release_all();server.close()
        if business:business.close()
        if knowledge:knowledge.close()
        if pet:ui(pet.close)
        if memory:memory.close()
        recorder.close();store.close()
        report['source_hashes']={str(p.relative_to(Path(__file__).resolve().parents[1])):__import__('hashlib').sha256(p.read_bytes()).hexdigest()
                               for p in sorted((Path(__file__).resolve().parents[1]/'src/r10a').glob('*.py'))}
        (args.output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        ui(app.destroy)

def start():
    global hwnd
    hwnd=user.GetAncestor(app.winfo_id(),2)
    user.GetWindowThreadProcessId.argtypes=[W.HWND,ctypes.POINTER(W.DWORD)]
    foreground_thread=user.GetWindowThreadProcessId(user.GetForegroundWindow(),None)
    current_thread=ctypes.windll.kernel32.GetCurrentThreadId()
    attached=bool(foreground_thread and foreground_thread!=current_thread and user.AttachThreadInput(current_thread,foreground_thread,True))
    try:
        user.SetForegroundWindow.argtypes=[W.HWND];user.BringWindowToTop.argtypes=[W.HWND]
        user.BringWindowToTop(hwnd);user.SetForegroundWindow(hwnd);app.focus_force()
    finally:
        if attached:user.AttachThreadInput(current_thread,foreground_thread,False)
    app.after(300,lambda:threading.Thread(target=worker,daemon=True).start())
app.after(10,pump)
if args.manual_start:
    def manual_start():
        button.configure(text='Starting...',state='disabled')
        def launch():
            button.destroy();app.overrideredirect(True);app.update_idletasks();start()
        app.after(1000,launch)
    button=tk.Button(app,text='Start isolated benchmark',command=manual_start,font=('Segoe UI',14))
    button.place(x=650,y=540)
else:app.after(300,start)
app.after(240000,app.destroy);app.mainloop()
