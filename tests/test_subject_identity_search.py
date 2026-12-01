"""Typed subject evidence participates in derived 768D retrieval, not authority."""
from copy import deepcopy

from r10a.semantic import SemanticIndex
from r10a.skill_schema import PROCESSOR


class Embedding:
    model_id='fixture-subject-768';dimension=768
    def encode(self,text='',image=None):
        values=[0.]*768
        text=text.casefold()
        index=next((i for i,name in enumerate(('alice','bob','charlie')) if name in text),3)
        values[index]=1.;return values


def skill(name):
    effect={'schema':'witnessed-effect-v1','witnessed_postcondition':True,'precondition_did_not_hold':True,
        'context':{'identified':True,'subject_identity':{'status':'observed','fields':[
            {'role':'person','label':'person','value':name}]}}}
    return {'id':name,'level':'skill','description':'勤怠を表示','result_description':'勤怠',
            'scope':{'device':'fixture'},'execution_eligibility':'grounded','processor':PROCESSOR,
            'semantic_status':'evidence_bound','effect_contract':effect,'realizations':[{'effect':effect}]}


def test_subject_roles_survive_adding_other_work_and_keep_old_vectors(tmp_path):
    index=SemanticIndex(tmp_path/'semantic.sqlite3',Embedding())
    try:
        doc={'revision_id':'r1','abstractions':[skill('alice'),skill('bob')],'claims':[]}
        index.index_concepts(doc)
        assert index.retrieve_concepts('Bobの勤怠','r1',executable_only=True)[0]['node_id']=='bob'
        before=list(index._db.execute('SELECT source_hash,vector FROM semantic_vectors ORDER BY source_hash'))
        doc=deepcopy(doc);doc['revision_id']='r2';doc['abstractions'].append(skill('charlie'))
        index.index_concepts(doc)
        assert index.retrieve_concepts('Bobの勤怠','r2',executable_only=True)[0]['node_id']=='bob'
        after=dict(index._db.execute('SELECT source_hash,vector FROM semantic_vectors'))
        assert all(after[h]==v for h,v in before)
        assert any('person: bob' in row['text'] for row in index.records('bob'))
        assert 'charlie' not in {h['node_id'] for h in index.retrieve_concepts('Charlieの勤怠','r1',executable_only=True)}
        assert index.retrieve_concepts('Charlieの勤怠','r2',executable_only=True)[0]['node_id']=='charlie'
    finally:index.close()
