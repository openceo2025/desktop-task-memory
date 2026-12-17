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
    parser.add_argument('--data',type=Path)
    parser.add_argument('--doctor',action='store_true',help='環境・ローカル接続を読み取り診断')
    parser.add_argument('--replay-check',action='store_true',help='実操作なしの統合検証')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--knowledge-viewer', action='store_true', help='公開した記憶を読み取り専用のローカル閲覧画面で開く')
    parser.add_argument('--no-browser', action='store_true', help='記憶マップを自動で開かず、URLだけ端末に表示する')
    parser.add_argument('--demo',action='store_true',help='実画面を記録しない独立デモUI')
    parser.add_argument('--no-model-start',action='store_true',help='モデルサーバーを自動起動しない')
    parser.add_argument('--off',action='store_true',help='観察をOFFにした状態で起動')
    preview=parser.add_mutually_exclusive_group()
    preview.add_argument('--nightly-publish',action='store_true',
                         help='手動と指定時刻の整理を検証付き公開に切り替える')
    preview.add_argument('--nightly-preview',action='store_true',help='検証用コピーで、手動と夜間の整理を試す')
    preview.add_argument('--nightly-preview-once',action='store_true',help='検証用コピーで整理の候補を一回作る')
    preview.add_argument('--nightly-publish-once',action='store_true',
                         help='検証用コピーで全履歴を整理し、検証済みの版をMCP用に公開する')
    preview.add_argument('--nightly-now',action='store_true',
                         help='R10を閉じた状態で、使っているdataの夜間整理を今すぐ一回行い、公開する')
    parser.add_argument('--nightly-cpu-speech',action='store_true',
                        help='単発の検証で、接続済みCPUモデルによる音声整理を明示的に許可する')
    args=parser.parse_args()
    if args.nightly_cpu_speech and not args.nightly_publish_once:
        parser.error('--nightly-cpu-speech は --nightly-publish-once の検証時に指定してください。')
    if args.nightly_preview or args.nightly_preview_once or args.nightly_publish_once:
        if (args.data is None or args.data.resolve()==(ROOT/'data').resolve()
                or not (args.data/'memory.sqlite3').is_file() or args.demo):
            parser.error('夜間整理の検証には memory.sqlite3 を含む検証用コピーを --data で指定してください。')
    if args.data is None:
        args.data=ROOT/'data'
    if args.knowledge_viewer:
        if any((args.demo, args.doctor, args.replay_check, args.nightly_now, args.nightly_preview,
                args.nightly_preview_once, args.nightly_publish, args.nightly_publish_once, args.off)):
            parser.error('--knowledge-viewer は記録・整理・診断モードと同時には使えません。')
        from .atlas_server import run_atlas
        run_atlas(args.data, open_browser=not args.no_browser)
        return
    if args.no_browser:
        parser.error('--no-browser は --knowledge-viewer と一緒に指定してください。')
    if args.nightly_now:
        from .nightly_run import run_nightly_now
        raise SystemExit(run_nightly_now(args.data))
    if args.nightly_preview_once or args.nightly_publish_once:
        from contextlib import closing
        from .knowledge_store import KnowledgeStore
        if args.nightly_publish_once:
            from .nightly_memory import publish_verification_copy as organize
        else:
            from .nightly import prepare_verification_copy as organize

        preferences_path=args.data/'preferences.json'
        preferences=json.loads(preferences_path.read_text(encoding='utf-8')) if preferences_path.is_file() else {}
        setup={'start_embedding':not args.no_model_start,'allow_cpu_speech':args.nightly_cpu_speech,
               'learn_explanations':preferences.get('learn_explanations',True)} if args.nightly_publish_once else {}
        with closing(KnowledgeStore(args.data/'knowledge.sqlite3')) as knowledge:
            report=organize(knowledge,args.data/'memory.sqlite3',int(preferences.get('dream_hour',3)),**setup)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        if report['state']!=('complete' if args.nightly_publish_once else 'prepared'):
            raise SystemExit(1)
        return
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
        # One R10 per data folder: a second window, or tonight's organization
        # started from Run-R10-Nightly.cmd, must not write under this one.
        from .nightly_run import DataFolderBusy,hold_data_folder
        try:hold=hold_data_folder(args.data,'app')
        except DataFolderBusy as busy:
            print(busy,file=sys.stderr);raise SystemExit(1)
        controller=Controller(args.data,auto_model=not (args.no_model_start or args.nightly_preview),
                              nightly_preview=args.nightly_preview,nightly_publish=args.nightly_publish)
        controller.data_folder_hold=hold
    if args.off: controller.set_observing(False)
    controller.start()
    try: ui_main(controller)
    finally: controller.close()


if __name__=='__main__': main()
