"""Child process for hard-exit tests. Its driver only changes artificial images."""
import hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace

repo=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(repo/'src'),str(repo/'tests')]
from PIL import Image
from r10a.business import BusinessMemory,BusinessExecutor,BusinessPlan
from r10a.store import Store
from r10a.passive import PassiveMemory
from r10a.grounding import Grounder,VisualMatch
from r10a.runtime import GraphMachine
from test_business import Selector

root=Path(sys.argv[1]);boundary=sys.argv[2]
spec=json.loads((root/'restart-spec.json').read_text())
scenes={name:Image.open(root/(name+'-restart.png')).convert('RGB') for name in spec['words']}
words={hashlib.sha256(image.tobytes()).hexdigest():[VisualMatch(tuple(m['bbox']),1.,'fixture',m['text'])
       for m in spec['words'][name]] for name,image in scenes.items()}
ocr=SimpleNamespace(read=lambda image:words.get(hashlib.sha256(image.tobytes()).hexdigest(),[]))
grounder=Grounder(ocr=ocr);store=Store(root/'memory.sqlite3')
passive=PassiveMemory(store,root/'passive.sqlite3',ocr,grounder)
memory=BusinessMemory(passive,root/'business.sqlite3');memory.refresh()

class Driver:
    def capture(self):return scenes[(root/'restart-state.txt').read_text()].copy()
    def window_rect(self):return [0,0,600,450]
    def release_all(self):pass
    def execute(self,primitive,args,cancel):
        if cancel.is_set():raise InterruptedError()
        if boundary=='driver_before_input':os._exit(73)
        with (root/'restart-actions.jsonl').open('a') as log:
            log.write(json.dumps({'primitive':primitive.value,'args':args})+'\n');log.flush();os.fsync(log.fileno())
        with (root/'restart-next.txt').open('w') as state:
            state.write('Beta' if args['target'][1]>270 else 'Alpha');state.flush();os.fsync(state.fileno())
        os.replace(root/'restart-next.txt',root/'restart-state.txt')
        if boundary=='driver_after_input':os._exit(73)

machine=GraphMachine(store,Driver(),grounder,Selector(),approval_mode=lambda:False);machine.preview_seconds=0
original=machine.await_visual
machine.await_visual=lambda condition,*args:original({**condition,'timeout':0,'stable_frames':1},*args)
def crash(kind,payload):
    if kind==boundary:os._exit(73)  # No finally, SQLite close or owner release.
machine.emit=crash
plan=BusinessPlan(**spec['plan'])
BusinessExecutor(memory,machine,crash).run(plan,'hard-exit')
raise SystemExit('expected the configured boundary to terminate this worker')
