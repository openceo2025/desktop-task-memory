from types import SimpleNamespace
import hashlib
from pathlib import Path

import pytest
from PIL import Image,ImageDraw

from r10a.consolidation import Consolidator
from r10a.grounding import Grounder,VisualMatch
from r10a.knowledge_schema import canonical
from r10a.knowledge_store import KnowledgeStore
from r10a.passive import PassiveMemory
from r10a.physical_fields import extract_physical_fields
from r10a.schema import Node,ArgumentBinding as B
from r10a.skill_induction import SkillLearner,input_windows,device_scope
from r10a.store import Store


def test_physical_values_keep_key_sequences_and_share_only_the_same_field(tmp_path):
    words={}
    def scene(value=''):
        image=Image.new('RGB',(480,280),'#ececf0');draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,479,30),fill='#243b61')
        draw.text((15,12),'Input console',fill='white')
        draw.text((15,85),'Order',fill='black');draw.text((15,175),'Customer',fill='black')
        draw.rectangle((190,80,330,120),fill='white',outline='#555577')
        draw.text((200,88),value,fill='black')
        matches=[VisualMatch((15,85,55,99),1,'fixture','Order'),
                 VisualMatch((15,175,80,189),1,'fixture','Customer')]
        if value:matches.append(VisualMatch((200,88,220,102),1,'fixture',value))
        words[hashlib.sha256(image.tobytes()).hexdigest()]=matches
        return image
    ocr=SimpleNamespace(read=lambda image:words.get(hashlib.sha256(image.tobytes()).hexdigest(),[]))
    store=Store(tmp_path/'source.sqlite3');passive=PassiveMemory(store,tmp_path/'passive.sqlite3',ocr,Grounder(ocr=ocr))
    try:
        clock=0;rect=[190,80,140,40]
        for value in ('A','B'):
            before=scene('' if value=='A' else 'A');after=scene(value)
            sequence=[('click_left',{'target':[250,100]},before,before)]
            if value=='B':sequence.append(('key_chord',{'keys':['ctrl','a']},before,before))
            sequence.extend([('key_chord',{'keys':[value.lower()]},before,after),
                             ('key_chord',{'keys':['enter']},after,after)])
            for primitive,args,image,outcome_image in sequence:
                path=tmp_path/f'{clock}-before.png';image.save(path)
                crop=tmp_path/f'{clock}-crop.png';image.crop((190,80,330,120)).save(crop)
                outcome=tmp_path/f'{clock}-after.png';outcome_image.save(outcome)
                node=Node(primitive,{k:B.fixed(v) for k,v in args.items()},metadata={'window_rect':[0,0,480,280]})
                raw={'primitive':primitive,'args':args,'input_method':'physical','window_rect':[0,0,480,280],
                     'device':device_scope()['device'],
                     'clock_id':'fixture','action_started_at':clock,'action_ended_at':clock+.05,
                     'before_captured_at':clock-.05,'context':'same-owner',
                     'outcomes':[{'captured_at':clock+.3,'screenshot_path':str(outcome)}]}
                if primitive=='click_left':raw['crop_rect']=rect
                store.add_node(node,path,crop if primitive=='click_left' else None,raw_event=raw)
                clock+=1
        records=passive.observations();before=canonical([[n.to_dict(),o.to_dict()] for n,o in records])
        fields=extract_physical_fields(passive,records)
        assert len(fields)==2,fields
        assert fields[0]['field_id']==fields[1]['field_id']
        assert {f['value'] for f in fields}=={'A','B'}
        assert all(f['replay_method']=='observed_physical_sequence' and f['status']=='observed_variation' for f in fields)
        assert [0,1,2] in input_windows(passive,records,2)
        assert canonical([[n.to_dict(),o.to_dict()] for n,o in passive.observations()])==before
        assert all(n.primitive.value!='type_text' for n,o in records)
        # An entire observed field-input sequence is reusable; incomplete
        # prefixes and arbitrary new Unicode text are not executable shortcuts.
        class ProposalModel:
            model='fixture-only';url='disabled://fixture'
            def propose_skill(self,packet,images=()):
                if packet['action']['args'].get('keys')!=['enter']:
                    return {'description':'Unfinished input','result_marker_ids':[]}
                spans=[s for s in packet['spans'] if s['actions'][0]['primitive']=='click_left'
                       and all(a['primitive']=='key_chord' for a in s['actions'][1:])]
                span=min(spans,key=lambda s:len(s['actions']))
                marker=next(m for m in packet['markers'] if span['id'] in m['valid_span_ids'])
                return {'description':'Fill field with '+marker['text'],'span_id':span['id'],
                        'result_marker_ids':[marker['id']],'claims':[]}
        knowledge=KnowledgeStore(tmp_path/'knowledge.sqlite3')
        try:
            learner=SkillLearner(passive,knowledge,ProposalModel())
            report=learner.run_chunk(records,max_items=20)
            assert report['ready']==2,report
            tasks=learner.tasks(records)
            Consolidator(store,knowledge,grounder=passive.grounder,skill_learner=learner,
                         physical_fields=fields).run(tasks=tasks)
            doc=knowledge.read_revision()
            skills=[s for s in doc['abstractions'] if s['execution_eligibility']=='grounded']
            assert len(skills)==1,skills
            assert len(skills[0]['procedure_ids'])==2
            assert skills[0]['inputs'][0]['observed_values']==['A','B']
            assert any(o.get('field_id')==fields[0]['field_id'] and o['requires_fresh_verification'] for o in skills[0]['outputs'])
            assert all(o['node']['primitive']!='type_text' for o in doc['occurrences'])
            from r10a.business import BusinessMemory
            from r10a.skill_runtime import select_skill_plan
            from r10a.model import Selection
            from test_skill_memory import FixtureEmbedding
            class FieldSelector:
                def select_business(self,goal,options,context=''):
                    key=next(o.id for o in options if o.id!='ASK')
                    return Selection(key,{key:1.},'fixture',False)
                def validate_endpoint(self,*args):return Selection('complete',{'complete':1.},'fixture',False)
                def validate_skill_effect(self,*args):return Selection('same_effect',{'same_effect':1.},'fixture',False)
            memory=BusinessMemory(passive,tmp_path/'field-runtime.sqlite3',embedder=FixtureEmbedding(),knowledge_store=knowledge)
            try:
                memory.refresh();memory.semantic.index_concepts(doc)
                unsupported=select_skill_plan(memory,knowledge,'入力欄へ「C」を記入',FieldSelector())
                assert unsupported.state=='unresolved' and not unsupported.task_ids
                supported=select_skill_plan(memory,knowledge,'入力欄へ「B」を記入',FieldSelector())
                assert supported.state=='ready',supported.reason
                field_b=next(f for f in fields if f['value']=='B')
                assert set(field_b['input_observation_ids'])<=set(memory.tasks[supported.task_ids[0]]['source_observation_ids'])
            finally:memory.close()
        finally:knowledge.close()
    finally:passive.close();store.close()
