from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from .brand import APP_NAME


ROOT=Path(__file__).resolve().parents[2]


def doctor():
    from .model import discover_assets,discover_endpoints
    modules=['PIL','numpy','cv2','mss','sounddevice','winsdk','tkinter']
    assets=discover_assets()
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip()
    except (OSError,subprocess.TimeoutExpired) as exc: gpu=str(exc)
    return {'python':sys.executable,'version':platform.python_version(),'os':platform.platform(),
            'modules':{m:importlib.util.find_spec(m) is not None for m in modules},'gpu':gpu,
            'assets':{k:{'path':v,'exists':Path(v).is_file() if v else False} for k,v in assets.items()},
            'endpoints':[{k:v for k,v in e.items() if k!='props'} for e in discover_endpoints()]}


def replay_check(output):
    from .store import Store
    from .demo import seed_demo
    from .native import ReplayDriver
    from .grounding import Grounder
    from .runtime import GraphMachine
    with tempfile.TemporaryDirectory(prefix='r10a-replay-') as directory:
        folder=Path(directory); store=Store(folder/'memory.sqlite3')
        nodes,frames=seed_demo(store,folder/'fixture')
        driver=ReplayDriver(frames)
        events=[]
        vm=GraphMachine(store,driver,Grounder(),emit=lambda kind,payload:events.append({'kind':kind,**payload}),
                        approval_mode=lambda:False)
        started=time.perf_counter()
        state=vm.run(nodes[0].id,'名前を入力して保存する')
        result={'scope':'synthetic replay (no native input, no SLM)',
                'state':state,'success':state=='completed' and len(driver.actions)==3,
                'actions':driver.actions,'elapsed_ms':(time.perf_counter()-started)*1000,'events':events}
        store.close()
    if output:
        output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=f'{APP_NAME} — 画面と入力から手続き知を学ぶ')
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--doctor',action='store_true',help='環境・ローカル接続を読み取り診断')
    parser.add_argument('--replay-check',action='store_true',help='実操作なしの統合検証')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--demo',action='store_true',help='実画面を記録しない独立デモUI')
    parser.add_argument('--no-model-start',action='store_true',help='モデルサーバーを自動起動しない')
    parser.add_argument('--off',action='store_true',help='観察をOFFにした状態で起動')
    args=parser.parse_args()
    if args.doctor:
        report=doctor()
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2)); return
    if args.replay_check:
        result=replay_check(args.output)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if not result['success']: raise SystemExit(1)
        return
    from .controller import Controller
    from .native import dpi_aware,ReplayDriver
    from .ui import main as ui_main
    dpi_aware()
    if args.demo:
        from .demo import seed_demo,screen
        controller=Controller(args.data/'demo',native=False,driver=ReplayDriver([screen()]),auto_model=False)
        if not controller.store.list_nodes():
            _,frames=seed_demo(controller.store,args.data/'demo'/'fixture')
            controller.driver.frames=frames
        else:
            controller.driver.frames=[screen(),screen(),screen(APP_NAME),screen(APP_NAME,True)]
        controller.observer.latest=screen()
        controller.status='デモ用の合成画面です。PCの観察・操作は行いません。'
    else:
        controller=Controller(args.data,auto_model=not args.no_model_start)
    if args.off: controller.set_observing(False)
    controller.start()
    try: ui_main(controller)
    finally: controller.close()


if __name__=='__main__': main()
