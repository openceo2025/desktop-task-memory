"""Run a saved graph on Windows and retain trial evidence and honest metrics.

The caller sets up the initial state through visible UI. This tool never resets
an application's internal state. A foreground HWND guard rejects every input
after focus changes. Original recording databases should not be passed here:
use a benchmark copy so execution evidence remains a separate dataset.
"""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
from dataclasses import asdict
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r10a.native import NativeDriver,foreground_rect
from r10a.store import Store
from r10a.grounding import Grounder
from r10a.runtime import GraphMachine
from r10a.model import LocalModelServer,LocalSelector,Candidate
from r10a.schema import new_id,utcnow


class _ForegroundPermit:
    """Preserve the cancellation contract while revoking every input on blur."""
    def __init__(self,cancel,check_target):
        self.cancel,self.check_target=cancel,check_target

    def is_set(self):
        if self.cancel.is_set():return True
        self.check_target()
        return False

    def set(self):
        self.cancel.set()

    def wait(self,seconds=None):
        deadline=None if seconds is None else time.monotonic()+max(0,seconds)
        while True:
            if self.is_set():return True
            remaining=None if deadline is None else deadline-time.monotonic()
            if remaining is not None and remaining<=0:return False
            if self.cancel.wait(.025 if remaining is None else min(.025,remaining)):
                return True


class GuardedDriver(NativeDriver):
    def __init__(self,hwnd):
        super().__init__(); self.hwnd=hwnd
    def check_target(self):
        user=ctypes.windll.user32
        user.GetForegroundWindow.restype=wintypes.HWND
        if user.GetForegroundWindow()!=self.hwnd:
            raise RuntimeError('Target lost foreground; no input sent')

    def capture(self):
        self.check_target()
        return super().capture()

    def window_rect(self):
        self.check_target()
        return super().window_rect()

    def execute(self,primitive,args,cancel):
        self.check_target()
        left,top,right,bottom=foreground_rect()
        for name in ('target','start','end'):
            if name in args:
                x,y=args[name]
                if not left<=x<right or not top<=y<bottom:
                    raise RuntimeError('Resolved input lies outside the target window')
        # NativeDriver polls cancellation before each key/code unit and during
        # movement. Checking only once above lets a focus switch redirect the
        # remaining characters or drag movement to another application's window.
        permit=_ForegroundPermit(cancel,self.check_target)
        super().execute(primitive,args,permit)
        # Screenshots and conditional branches must observe the settled wheel
        # animation, rather than immediately taking another scroll decision.
        if str(getattr(primitive,'value',primitive))!='wait': permit.wait(.45)


def summarize(events,state,elapsed,conditions):
    finished=next((e['payload'] for e in reversed(events) if e['kind']=='finished'),{})
    actions=[e for e in events if e['kind']=='action_start']
    results=[e for e in events if e['kind']=='action_result']
    interventions=sum(e['kind'] in ('need_help','approval','feedback') for e in events)
    wrong=sum(e['kind']=='feedback' and e['payload'].get('kind')=='wrong' for e in events)
    return {'conditions':conditions,'state':state,'elapsed_seconds':elapsed,
            'goal_success':finished.get('goal_verified',False),'all_steps_verified':finished.get('all_steps_verified',False),
            'actions':len(actions),'interventions':interventions,'confirmed_wrong_operations':wrong,
            'wrong_operations_annotation':'human annotation required; absent feedback is not proof of zero errors',
            'screen_mismatches':sum(e['payload'].get('state')=='mismatch' for e in results),
            'local_model_choices':sum(e['kind'] in ('choice','entry_choice') and e['payload'].get('source')=='local_token_logprobs' for e in events)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',required=True,type=Path)
    parser.add_argument('--start-node',required=True)
    parser.add_argument('--goal',required=True)
    parser.add_argument('--hwnd',required=True,type=int)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--url')
    parser.add_argument('--conditions',default='{}')
    parser.add_argument('--interactive',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    server=None; store=Store(args.database)
    try:
        url=args.url
        if not url:
            server=LocalModelServer(args.output/'model'); status=server.start(); url=status['url']
        selector=LocalSelector(url)
        print(json.dumps({'ready':True,'model':selector.health().get('model_path'),'owned_model':bool(server and server.process)},ensure_ascii=False),flush=True)
        driver=GuardedDriver(args.hwnd)
        machine=GraphMachine(store,driver,Grounder(),selector,approval_mode=lambda:False)
        def trial(conditions):
            session=new_id(); started=time.perf_counter()
            store.log_event('trial_started',{'goal':args.goal,'conditions':conditions,'created_at':utcnow()},session_id=session)
            node=store.get_node(args.start_node)
            candidates=[Candidate(node.id,node.metadata.get('task_label',node.label)),
                        Candidate('ASK','この画面からこの手順を始められない。人間に確認する'),
                        Candidate('GIVEUP','記憶した手順では達成できない')]
            entry=selector.select(args.goal,candidates,image=driver.capture())
            store.log_event('entry_choice',asdict(entry),session_id=session)
            if entry.uncertain or entry.selected_id!=node.id:
                state='entry_unresolved'
                store.log_event('need_help',{'message':'入口を確定できません','selection':asdict(entry)},session_id=session)
            else: state=machine.run(node.id,args.goal,session_id=session)
            events=list(reversed(store.list_events(limit=10000,session_id=session)))
            result=summarize(events,state,time.perf_counter()-started,conditions)
            result.update(session_id=session,created_at=utcnow(),entry=asdict(entry))
            store.log_event('trial_finished',result,session_id=session)
            (args.output/(session+'.json')).write_text(json.dumps({'metrics':result,'events':events},ensure_ascii=False,indent=2),encoding='utf8')
            print(json.dumps(result,ensure_ascii=False),flush=True)
        if args.interactive:
            for line in sys.stdin:
                value=json.loads(line)
                if value.get('command')=='close': break
                if value.get('command')!='run': raise ValueError('Use run or close')
                trial(value.get('conditions',{}))
        else: trial(json.loads(args.conditions))
    finally:
        if server: server.close()
        store.close()
        print(json.dumps({'owned_model_closed':server is None or server.process is None}),flush=True)


if __name__=='__main__': main()
