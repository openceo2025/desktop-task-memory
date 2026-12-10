"""Measure full nightly publication on synthetic history or check a local copy."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from PIL import Image, ImageDraw, ImageFont
from r10a.embedding import EmbeddingServer, LocalEmbedder
from r10a.grounding import VisualMatch
from r10a.knowledge_mcp import KnowledgeMCP
from r10a.knowledge_reader import KnowledgeReader, readonly
from r10a.knowledge_store import KnowledgeStore
from r10a.nightly_memory import publish_verification_copy
from r10a.schema import ArgumentBinding, Edge, Node
from r10a.store import Store


def check_witness(call, row, revision, case):
    """Compare the entire selected route with an independently recorded witness."""
    options = dict(procedure_id=row['procedure_id'], entry_index=row['recommended_entry_index'], revision=revision)
    steps = []
    offset = 0
    while True:
        page = call('r10_get_procedure', **options, offset=offset)
        ids = [step['observation_id'] for step in page['steps']]
        if page['knowledge_revision'] != revision or page.get('diagnostics') or not ids:
            return False, False, False
        if offset == 0:
            procedure = page
        if page['total_steps'] != procedure['total_steps']:
            return False, False, False
        steps.extend(ids)
        next_offset = page.get('next_offset')
        if next_offset is None:
            break
        if next_offset != len(steps) or next_offset >= page['total_steps']:
            return False, False, False
        offset = next_offset
    ordered = steps == case.get('expected_steps') and len(steps) == procedure['total_steps']
    entities = procedure.get('entities', {})
    ordered &= all(entities.get(key) == value for key,value in case.get('entities',{}).items())
    fields = procedure.get('physical_fields', [])
    bindings = all(sum(all(actual.get(key)==value for key,value in expected.items()) for actual in fields)==1
                   for expected in case.get('bindings', []))
    result_hash = case.get('result_sha256')
    if not ordered or not result_hash or not page['steps'][-1]['evidence']['after']['available']:
        return ordered, bindings, False
    try:
        proof = call('r10_get_evidence', observation_id=steps[-1],role='after',revision=revision)
    except (OSError, KeyError, ValueError):
        return ordered, bindings, False
    verified = (proof['historical'] and proof['knowledge_revision']==revision and
                proof['observation_id']==steps[-1] and proof['sha256']==result_hash)
    return ordered, bindings, verified


def measure_mcp(root, embedder, cases, *, expected_revision=None, owners=None):
    """Score MCP retrieval of recorded evidence; nothing here executes or judges a live screen.

    With ``owners`` (procedure ID -> fixture tag) each case is also listed with
    the tag of the first candidate, so a wrong subject or date is visible.
    Only synthetic benchmarks pass it: company acceptance output stays aggregate.
    """
    mcp = KnowledgeMCP(KnowledgeReader(root,embedder))
    def call(tool, **args):
        return mcp.call(tool,args)['structuredContent']

    status = call('r10_knowledge_status')
    revision = status['knowledge_revision']
    result = {'positive':0,'negative':0,'top1_correct':0,'wrong_first':0,'no_candidate':0,
              'negative_with_candidate':0,'field_checks':0,'field_matches':0,'evidence_matches':0,
              'ordered_routes':0,'old_witnesses':0,'new_witnesses':0,
              'seconds':[],'semantic_ready':bool(status.get('nightly_publication') and
                                                 (expected_revision is None or revision==expected_revision)),
              # Separate stages: a candidate, a saved-screen execution decision,
              # and a completed job on the current screen are never the same claim.
              'saved_screen_execution':'not_evaluated','current_screen_completion':'not_performed'}
    details = []
    for case in cases:
        started = time.perf_counter()
        response = call('r10_search_memory',query=case['query'])
        if response.get('knowledge_revision')!=revision or response.get('retrieval',{}).get('dimension')!=768:
            result['semantic_ready'] = False
        rows = response.get('procedures',[])
        expected = case.get('expected')
        row = {'case':case.get('name'),'candidate':bool(rows),
               'first':(owners or {}).get(rows[0]['procedure_id'],'unknown') if rows else None}
        if expected is None:
            result['negative'] += 1
            result['negative_with_candidate'] += bool(rows)
        else:
            result['positive'] += 1
            bindings = case.get('bindings', [])
            result['field_checks'] += bool(bindings)
            row.update(top1=False,ordered_route=False,fields=None if not bindings else False,final_image=False)
            if not rows:
                result['no_candidate'] += 1
            elif not (expected==rows[0]['procedure_id'] or expected in rows[0]['label']):
                result['wrong_first'] += 1
            else:
                result['top1_correct'] += 1
                ordered, bound, evidence = check_witness(call,rows[0],revision,case)
                result['ordered_routes'] += ordered
                result['field_matches'] += bool(bindings) and bound and ordered
                result['evidence_matches'] += evidence
                row.update(top1=True,ordered_route=ordered,final_image=evidence)
                if bindings:
                    row['fields'] = bound and ordered
                if evidence and case.get('history') in ('old','new'):
                    result[case['history']+'_witnesses'] += 1
        result['seconds'].append(round(time.perf_counter()-started,4))
        details.append(row)
    if owners is not None:
        result['cases'] = details
    return result


def _source_proof(data):
    """Hash the logical recording and source assets on the disposable benchmark."""
    database = data/'memory.sqlite3'
    with readonly(database) as db:
        checksum = hashlib.sha256()
        for statement in db.iterdump():
            checksum.update(statement.encode())
    assets = sorted((data/'memory.assets').glob('*.png'))
    return (checksum.hexdigest(),
            [(path.name,hashlib.sha256(path.read_bytes()).hexdigest()) for path in assets])


def _identify_expected_routes(cases, procedures):
    for case in cases:
        ids = [p['id'] for p in procedures if any(
            entry['source_observation_ids']==case['expected_steps'] for entry in p['entries'])]
        if len(ids)==1:
            case['expected'] = ids[0]


def audit_copy(root, embedder, cases):
    if not isinstance(cases,list) or not cases:
        raise ValueError('A nonempty list of acceptance cases is required')
    for case in cases:
        if not isinstance(case,dict) or not isinstance(case.get('query'),str) or not case['query'].strip():
            raise ValueError('Each case needs a query')
        if 'expected' not in case:
            continue
        if (not isinstance(case['expected'],str) or not case['expected'].strip()
                or case.get('history') not in ('old','new')
                or not isinstance(case.get('expected_steps'),list) or not case['expected_steps']
                or not all(isinstance(oid,str) and oid for oid in case['expected_steps'])
                or not re.fullmatch(r'[0-9a-f]{64}',case.get('result_sha256',''))
                or not isinstance(case.get('entities',{}),dict)
                or not isinstance(case.get('bindings',[]),list)):
            raise ValueError('Each positive case needs a history group, complete route and expected result image hash')
        for binding in case.get('bindings',[]):
            if (not isinstance(binding,dict) or not {'role','value_type','commit_observation_id','value_evidence_sha256'} <= binding.keys()
                    or not all(isinstance(value,str) and value for value in binding.values())
                    or binding['commit_observation_id'] not in case['expected_steps']
                    or not re.fullmatch(r'[0-9a-f]{64}', binding['value_evidence_sha256'])):
                raise ValueError('Each field binding needs a role, type, commit step and image hash')
    with readonly(root/'knowledge.sqlite3') as db:
        head = list(db.execute('''SELECT (SELECT revision_id FROM knowledge_active WHERE singleton=1),
                           COALESCE((SELECT MAX(id) FROM knowledge_switches),0)''').fetchone())
    checks = measure_mcp(root,embedder,cases,expected_revision=head[0])
    from company_diagnostics import audit_nightly
    report = audit_nightly(root,expected_head=head)
    run = (report.get('runs') or [{}])[0]
    if 'elapsed_seconds' in run:
        checks['organization_seconds'] = run['elapsed_seconds']
    if 'capacity' in run:
        checks['capacity'] = run['capacity']
    checks['published_within_hour'] = (run.get('is_current_publication') and run.get('state')=='complete'
                                       and 0<run.get('elapsed_seconds',0)<=3600)
    coverage = run.get('coverage',{})
    checks['all_observations_covered'] = bool(coverage) and coverage.get('observations')==(
        coverage.get('active_occurrences',0)+coverage.get('dormant_observations',0)+coverage.get('excluded_observations',0))
    old = {case['expected_steps'][-1] for case in cases if case.get('history')=='old' and case.get('expected_steps')}
    new = {case['expected_steps'][-1] for case in cases if case.get('history')=='new' and case.get('expected_steps')}
    checks['passed'] = bool(checks['semantic_ready'] and checks['published_within_hour']
        and checks['all_observations_covered'] and old and new and not old.intersection(new)
        and checks['old_witnesses'] and checks['new_witnesses'] and checks['negative']>0
        and checks['top1_correct']==checks['positive']==checks['ordered_routes']==checks['evidence_matches']
        and checks['field_matches']==checks['field_checks']>0)
    checks['scope'] = 'mcp_retrieval_and_recorded_evidence'
    checks['execution_performed'] = False
    return checks


class SyntheticScreens:
    def __init__(self, root):
        self.root = root
        self.words = {}
        self.calls = 0
        self.font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)

    def screen(self, name):
        path = self.root/(hashlib.sha256(name.encode()).hexdigest()+'.png')
        canvas = Image.new('RGB',(440,256),'white')
        drawing = ImageDraw.Draw(canvas)
        spans = []
        for row,line in enumerate(name.splitlines()):
            point = (45,105+row*36)
            drawing.text(point,line,fill='black',font=self.font)
            spans.append(VisualMatch(drawing.textbbox(point,line,font=self.font),1.,'fixture',line))
        self.words[hashlib.sha256(canvas.tobytes()).digest()] = spans
        if not path.exists():
            canvas.save(path)
        return path

    def read(self, image):
        self.calls += 1
        return self.words.get(hashlib.sha256(image.tobytes()).digest(),[])

    FIELDS = ([210,100,160,42],[210,190,160,42])
    WINDOW = [0,0,620,350]

    def timesheet(self, subject, day, values=('',''), focus=None, saved=False):
        """One time-entry form whose subject and date are visible in the same frame."""
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
        canvas = Image.new('RGB',(620,350),'#ececf0')
        drawing = ImageDraw.Draw(canvas)
        spans = []

        def text(point, value, fill='black'):
            drawing.text(point,value,font=font,fill=fill)
            spans.append(VisualMatch(drawing.textbbox(point,value,font=font),1.,'fixture',value))

        drawing.rectangle((0,0,619,40),fill='#253b61')
        text((20,8),'Timesheet',fill='white')
        text((25,52),subject)
        text((400,52),day)
        for index,((x,y,w,h),label,value) in enumerate(zip(self.FIELDS,('Start time','End time'),values)):
            text((25,y+8),label)
            drawing.rectangle((x,y,x+w,y+h),fill='white',outline='#175dce' if focus==index else '#555555',width=3)
            if value:
                text((x+12,y+8),value)
        text((470,280),'Save')
        if saved:
            # The application's own visible confirmation, not a fixture label.
            text((25,280),'Saved')
        key = hashlib.sha256(canvas.tobytes())
        self.words[key.digest()] = spans
        path = self.root/(key.hexdigest()+'.png')
        if not path.exists():
            canvas.save(path)
        return path


def add_background(store, screen, count, edge_count, date):
    node_ids = []
    with store.transaction():
        for i in range(count):
            recorded_at = (date+timedelta(milliseconds=i)).isoformat()
            node=Node('move',{'target':ArgumentBinding.fixed([20,20])},
                      created_at=recorded_at)
            store.add_node(node,screen,raw_event={'primitive':'move','args':{'target':[20,20]}})
            store._conn.execute("""UPDATE observations SET created_at=?,data=json_set(data,'$.created_at',?)
                WHERE id IN (SELECT observation_id FROM node_observations WHERE node_id=?)""",
                (recorded_at,recorded_at,node.id))
            node_ids.append(node.id)
        for left,right in zip(node_ids[:edge_count],node_ids[1:edge_count+1]):
            store.add_edge(Edge(left,right))


def add_job(store, screens, title, offset, *, date=None, screen_note=''):
    before=screens.screen('Open '+title+screen_note)
    after=store.import_image(screens.screen(title+screen_note))
    action={'target':[89,118]}
    at=offset*2.+10.
    event={'primitive':'click_left','args':action,'window_rect':[0,0,440,256],'clock_id':'synthetic',
           'crop_rect':[30,85,250,70],'before_captured_at':at-.1,'action_started_at':at,
           'action_ended_at':at+.1,'outcomes':[{'screenshot_path':after,'captured_at':at+.5}]}
    with Image.open(before) as image:
        crop=screens.root/'crop.png'
        image.crop((30,85,280,155)).save(crop)
    node = store.add_node(Node('click_left',{'target':ArgumentBinding.fixed(action['target'])},
                       label='Open '+title,metadata={'window_rect':[0,0,440,256]}),before,crop,event)
    observation_id = store.observations(node.id)[0].id
    if date:
        stamp = date.isoformat()
        with store.transaction():
            store._conn.execute("UPDATE observations SET created_at=?,data=json_set(data,'$.created_at',?) WHERE id=?",
                                (stamp,stamp,observation_id))
    return {'expected_steps':[observation_id],
            'result_sha256':hashlib.sha256(Path(after).read_bytes()).hexdigest()}


def add_timesheet(store, screens, subject, date, values, offset):
    """Record a physical click, typed values, Tab and Enter; return the witnessed contract.

    The expected route, field commits and value images are fixed here from the
    recorded frames, independent of OCR spelling and of published procedure IDs.
    """
    from r10a.skill_induction import device_scope

    day = f'{date:%Y-%m-%d}'
    def frame(entered=('',''), focus=None, saved=False):
        return screens.timesheet(subject,day,entered,focus,saved)
    start, end = values
    steps = [('click_left',{'target':[280,120]},frame(),frame(focus=0))]
    for index,char in enumerate(start):
        steps.append(('key_chord',{'keys':['shift',';'] if char==':' else [char]},
                      frame((start[:index],''),0),frame((start[:index+1],''),0)))
    steps.append(('key_chord',{'keys':['tab']},frame((start,''),0),frame((start,''),1)))
    for index,char in enumerate(end):
        steps.append(('key_chord',{'keys':['shift',';'] if char==':' else [char]},
                      frame((start,end[:index]),1),frame((start,end[:index+1]),1)))
    steps.append(('key_chord',{'keys':['enter']},frame(values,1),frame(values,saved=True)))
    ids = []
    results = []
    device = device_scope()['device']
    for index,(primitive,args,before,after) in enumerate(steps):
        at = offset*2.+10.+index*.5
        result = store.import_image(after)
        event = {'primitive':primitive,'args':args,'input_method':'physical','device':device,
                 'window_rect':screens.WINDOW,'clock_id':'synthetic','before_captured_at':at-.05,
                 'action_started_at':at,'action_ended_at':at+.05,
                 'outcomes':[{'screenshot_path':result,'captured_at':at+.3}]}
        crop = None
        if primitive=='click_left':
            x,y = args['target']
            event['crop_rect'] = [x-70,y-34,140,68]
            crop = screens.root/'crop.png'
            with Image.open(before) as image:
                image.crop((x-70,y-34,x+70,y+34)).save(crop)
        node = store.add_node(Node(primitive,{key:ArgumentBinding.fixed(value) for key,value in args.items()},
                                   metadata={'window_rect':screens.WINDOW}),before,crop,event)
        observation_id = store.observations(node.id)[0].id
        stamp = (date+timedelta(seconds=index*2)).isoformat()
        with store.transaction():
            store._conn.execute("UPDATE observations SET created_at=?,data=json_set(data,'$.created_at',?) WHERE id=?",
                                (stamp,stamp,observation_id))
        ids.append(observation_id)
        results.append(hashlib.sha256(Path(result).read_bytes()).hexdigest())
    tab = len(start)+1
    return {'expected_steps':ids,'result_sha256':results[-1],
            'bindings':[{'role':'start_time','value_type':'time','commit_observation_id':ids[tab],
                         'value_evidence_sha256':results[tab]},
                        {'role':'end_time','value_type':'time','commit_observation_id':ids[-1],
                         'value_evidence_sha256':results[-1]}]}


def benchmark(root, embedder):
    data=root/'data'
    data.mkdir()
    assets=root/'synthetic-screens'
    assets.mkdir()
    screens=SyntheticScreens(assets)
    clock=datetime.now(timezone.utc).replace(hour=1)
    observations = 9331
    original=['Payroll register','Inventory count','Tax ledger','Label printer','Safety checklist']
    added=['Courier dispatch']
    unique=['Distinct work '+str(i).zfill(3) for i in range(199)]
    runs={}
    with Store(data/'memory.sqlite3') as store, closing(KnowledgeStore(data/'knowledge.sqlite3')) as knowledge:
        def night(name):
            start=time.perf_counter()
            reads=screens.calls
            current=publish_verification_copy(knowledge,store.path,ocr=screens,embedder=embedder,wall=lambda:clock)
            if current['state']!='complete':
                raise RuntimeError(f'{name} did not publish: {current["state"]}, {current["phase"]}, {current.get("reason")}')
            metrics=current['verification']
            runs[name]={'elapsed_seconds':round(time.perf_counter()-start,3),'phase_seconds':current['phase_seconds'],
                        'capacity':current.get('capacity'),
                        'coverage':metrics['coverage'],'ocr_calls':screens.calls-reads,
                        'route_embeddings_created':metrics['route_embeddings_created'],
                        'database_bytes':sum(p.stat().st_size for p in data.glob('*.sqlite3*')),
                        'switch':current['publication'][1]}
            (root/'progress.json').write_text(json.dumps(runs,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'round':name,**runs[name]},ensure_ascii=False),file=sys.stderr,flush=True)
            return current['publication'][0]

        add_background(store,screens.screen('Recorded work'),observations-len(original),7920,clock-timedelta(days=7))
        witnesses={title:add_job(store,screens,title,i) for i,title in enumerate(original)}
        assert store.counts()['observations']==observations and store.counts()['edges']==7920
        first=night('initial')
        assert runs['initial']['coverage']['active_procedures']==len(original)
        clock+=timedelta(days=1)
        night('unchanged')
        assert runs['unchanged']['ocr_calls']==runs['unchanged']['route_embeddings_created']==0
        add_background(store,screens.screen('Recorded work'),198,0,clock)
        witnesses[added[0]]=add_job(store,screens,added[0],10000)
        clock+=timedelta(days=1)
        night('usual_addition')
        for i,title in enumerate(unique,20000):
            witnesses[title]=add_job(store,screens,title,i)
        clock+=timedelta(days=1)
        current=night('distinct_addition')
        assert runs['distinct_addition']['coverage']['active_procedures']==len(original)+len(added)+len(unique)
        checks=measure_mcp(data,embedder,[{'query':'Show the '+name+' screen','expected':name,**witnesses[name]}
                    for name in [*original,*added,unique[-1]]] + [{'query':'Erase the payroll records'}])
        knowledge.rollback(first)
        rollback=measure_mcp(data,embedder,[{'query':'Show the Payroll register screen','expected':original[0],
                                            **witnesses[original[0]]}])
        assert rollback['top1_correct']==rollback['evidence_matches']==1
        knowledge.rollback(current)
    return {'fixture':'synthetic_company_scale','initial_observations':9331,'initial_edges':7920,
            'runs':runs,'mcp':checks,'rollback_readback':rollback,'execution_performed':False}


def longitudinal(root, embedder, nights, *, real_ocr):
    """Publish one ordinary scheduled window for every day in a mixed history."""
    from r10a.grounding import WindowsOCR

    data = root/'data'
    assets = root/'synthetic-screens'
    data.mkdir()
    assets.mkdir()
    screens = SyntheticScreens(assets)
    ocr = WindowsOCR() if real_ocr else screens
    clock = datetime.now(timezone.utc).replace(hour=18,minute=0,second=0,microsecond=0)-timedelta(days=nights)
    runs = []
    cases = {}
    milestone_checks = []
    recorded = {}
    dated = {}
    subjects = ('Larch','Birch')

    def hours(day, position):
        # Distinct values per day and per person on the same day.
        return (f'0{8+position}:{(day*(7+4*position))%60:02d}',f'{17+position}:{(day*(13+4*position))%60:02d}')

    def owners():
        tags = {}
        position = {oid:(steps,index) for steps in recorded for index,oid in enumerate(steps)}
        for procedure in knowledge.active_snapshot()['procedures']:
            for entry in procedure['entries']:
                ids = tuple(entry['source_observation_ids'])
                tag = recorded.get(ids)
                if tag:
                    tags[procedure['id']] = tag
                elif ids and ids[0] in position:
                    # A route that stops inside a recorded job, e.g. mid-typing.
                    steps,index = position[ids[0]]
                    if steps[index:index+len(ids)]==ids:
                        tags.setdefault(procedure['id'],f'{recorded[steps]}|part {index+1}-{index+len(ids)}/{len(steps)}')
        return tags

    def published(selected):
        # Fix the expectation again from the witnessed steps on every morning.
        selected = [{**case,'expected':case['title']} for case in selected]
        _identify_expected_routes(selected,knowledge.active_snapshot()['procedures'])
        return [{**case,'route_published':case['expected']!=case['title']} for case in selected]

    with Store(data/'memory.sqlite3') as store, closing(KnowledgeStore(data/'knowledge.sqlite3')) as knowledge:
        for day in range(1,nights+1):
            date = clock-timedelta(hours=3)
            add_background(store,screens.screen('Recorded work '+str(day%5)),12,11,date)
            # Both people are handled on the same date: a matching date alone
            # must not bring the other person's result to the top.
            jobs = [('Daily work log', f'\n{subject}\n{date:%Y-%m-%d}', subject) for subject in subjects]
            if day%30==1:
                closing_topics = ('Asset register','Inventory closing','Payroll review','Equipment renewal')
                jobs.append((closing_topics[(day-1)//30], '', None))
            if day==nights:
                jobs.append(('Final shipping schedule', '', None))
            history = 'new' if day==nights else 'old'
            for i,(title,note,subject) in enumerate(jobs):
                witness = add_job(store,screens,title,day*100+i,date=date+timedelta(minutes=i+1),screen_note=note)
                recorded[tuple(witness['expected_steps'])] = f'{title}|{subject or ""}|{date:%Y-%m-%d}'
                if subject is None:
                    cases[title] = {'name':title,'title':title,'query':'Show '+title,'expected':title,
                                    'history':history,**witness}
                else:
                    dated[('daily',subject,day)] = {'name':f'daily|{subject}|day{day}','title':title,
                        'query':f'Daily work log for {subject} on {date:%Y-%m-%d}',
                        'expected':title,'history':history,**witness}
            for position,subject in enumerate(subjects):
                witness = add_timesheet(store,screens,subject,date+timedelta(minutes=20+5*position),
                                        hours(day,position),day*100+40+20*position)
                recorded[tuple(witness['expected_steps'])] = f'Timesheet|{subject}|{date:%Y-%m-%d}'
                dated[('timesheet',subject,day)] = {'name':f'timesheet|{subject}|day{day}','title':'Timesheet',
                    'query':f"Enter {subject}'s start and end time on the timesheet for {date:%Y-%m-%d}",
                    'expected':'Timesheet','history':history,**witness}
            milestone = day in (1,30,nights)
            before = _source_proof(data) if milestone else None
            semantic = data/'semantic.sqlite3'
            original_vectors = hashlib.sha256(semantic.read_bytes()).hexdigest() if milestone and semantic.is_file() else None
            started = time.perf_counter()
            run = publish_verification_copy(knowledge,store.path,ocr=ocr,embedder=embedder,
                                            scheduled=True,wall=lambda:clock)
            if run['state']!='complete':
                raise RuntimeError(f'Fixture day {day} did not publish: {run["state"]}, {run.get("reason")}')
            proof = run['verification']
            coverage = proof['coverage']
            assert coverage['observations']==coverage['active_occurrences']+coverage['dormant_observations']+coverage['excluded_observations']
            metric = {'day':day,'seconds':round(time.perf_counter()-started,3),'phases':run['phase_seconds'],
                      'capacity':run.get('capacity'),
                      'coverage':coverage,'ocr_calls':proof.get('ocr_calls'),
                      'rebuilt_procedures':proof.get('rebuilt_procedures'),
                      'reused_source_candidates':proof.get('reused_source_candidates'),
                      'extracted_source_candidates':proof.get('extracted_source_candidates'),
                      'reclaimed_generations':run['progress'].get('collected_generations',0),
                      'allocated_bytes':{path.name:path.stat().st_size for path in data.glob('*.sqlite3*')},
                      'original_image_count':len(list((data/'memory.assets').glob('*.png'))),
                      'published_generations':len(knowledge.revisions())}
            if milestone:
                assert before == _source_proof(data)
                assert original_vectors == (hashlib.sha256(semantic.read_bytes()).hexdigest() if semantic.is_file() else None)
                metric['original_image_bytes'] = sum(path.stat().st_size for path in (data/'memory.assets').glob('*.png'))
                revision = run['publication'][0]
                selected = published([dated[(kind,subject,day)] for kind in ('daily','timesheet') for subject in subjects])
                result = measure_mcp(data,embedder,selected,expected_revision=revision,owners=owners())
                for row,case in zip(result['cases'],selected):
                    row['route_published'] = case['route_published']
                milestone_checks.append({'day':day,'search':result,'source_unchanged':True})
            runs.append(metric)
            with (root/'progress.jsonl').open('a',encoding='utf-8') as journal:
                journal.write(json.dumps(metric,ensure_ascii=False)+'\n')
            clock += timedelta(days=1)
        # The final morning asks for earlier days of the same repeated jobs too.
        earlier = sorted({1,min(30,nights),nights})
        selected = published([*cases.values(),*(dated[(kind,subject,day)] for day in earlier
                                               for kind in ('daily','timesheet') for subject in subjects)])
        metrics = measure_mcp(data,embedder,[*selected,{'name':'unrecorded','query':'Delete the stock history'}],
                              owners=owners())
        for row,case in zip(metrics['cases'],selected):
            row['route_published'] = case['route_published']
    return {'fixture':'synthetic_mixed_nights_v2','windows_ocr':real_ocr,'runs':runs,'mcp':metrics,
            'subjects_per_day':len(subjects),'daily_job_milestones':milestone_checks,'execution_performed':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    bench=sub.add_parser('benchmark')
    bench.add_argument('--output',type=Path,required=True)
    bench.add_argument('--nights',type=int,choices=(30,100))
    bench.add_argument('--real-ocr',action='store_true')
    check=sub.add_parser('check')
    check.add_argument('--data',type=Path,required=True)
    check.add_argument('--cases',type=Path,required=True)
    check.add_argument('--output',type=Path,required=True)
    check.add_argument('--no-model-start',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    if args.mode=='benchmark':
        output.mkdir(parents=True,exist_ok=False)
        server=EmbeddingServer(output/'embedding')
        with closing(server):
            server.start()
            embedder = LocalEmbedder(server.url)
            if args.nights:
                report=longitudinal(output,embedder,args.nights,real_ocr=args.real_ocr)
            else:
                if args.real_ocr:
                    parser.error('--real-ocr requires --nights')
                report=benchmark(output,embedder)
        output=output/'report.json'
    else:
        cases=json.loads(args.cases.read_text(encoding='utf-8'))
        data=args.data.resolve()
        embedder=LocalEmbedder()
        from urllib.parse import urlparse
        port=urlparse(embedder.url).port
        if not args.no_model_start and port is not None:
            with closing(EmbeddingServer(data/'nightly-acceptance',port=port)) as server:
                server.start()
                report=audit_copy(data,embedder,cases)
        else:
            report=audit_copy(data,embedder,cases)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
    if args.mode=='check' and not report['passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
