"""Knowledge reads and additive external feedback; no PC execution tools."""
import json
import sys

from .knowledge_reader import GUIDANCE


def schema(properties=None,required=()):
    return {'type':'object','properties':properties or {},'required':list(required),'additionalProperties':False}


STRING={'type':'string'}
LIMIT={'type':'integer','minimum':1,'maximum':8,'default':5}
TOOLS=[
    ('r10_knowledge_status','Read the published revision, model identities and the latest raw recording date for timeline access.',schema()),
    ('r10_prepare_task','Start here for a compact review of one nightly task. Pass the human request; optionally '
     'a non-secret subject copied from both the request and current screen, not a guessed term. '
     'Only review_candidate returns arguments for r10_get_procedure and before/after r10_get_evidence. '
     'All other states: stop and clarify. Never authorizes execution or verifies the current screen.',
     schema({'query':{'type':'string','minLength':1,'maxLength':4000},
             'screen_anchor':{'type':'string','minLength':2,'maxLength':100}},['query'])),
    ('r10_search_memory','Retrieve relevant recorded nodes and procedures using the fixed local 768-dimensional index. '
     'For work just recorded, use mode=recent to match visible words in the latest 256 saved observations even before '
     'indexing or organisation. recent_recording.timeline supplies the date for reading the demonstration when its '
     'controls have no words. Similarity is a candidate hint, not proof. Fetch only needed evidence.',
     schema({'query':{'type':'string','minLength':1,'maxLength':4000},'limit':LIMIT,
             'mode':{'type':'string','enum':['semantic','keyword','recent'],'default':'semantic'}},['query'])),
    ('r10_get_procedure','Read one published recorded path, edges, variables and completion evidence. '
     'Page recorded steps with next_offset. Set archive_offset to list earlier witnessed routes for a nightly representative.',
     schema({'procedure_id':STRING,'entry_index':{'type':'integer','minimum':0,'default':0},
             'offset':{'type':'integer','minimum':0,'default':0},'limit':{'type':'integer','minimum':1,'maximum':30,'default':12},
             'archive_offset':{'type':'integer','minimum':0},'revision':STRING},['procedure_id'])),
    ('r10_get_node','Read one recorded operation and its actual incoming/outgoing graph edges. Coordinates are historical.',
     schema({'node_id':STRING,'observation_id':STRING,'revision':STRING},['node_id'])),
    ('r10_get_evidence','Fetch one historical image as image content. Prefer target crop, request before/after only as needed. '
     'For completion supply procedure_id and index. Never accepts arbitrary file paths.',
     schema({'observation_id':STRING,'procedure_id':STRING,
             'role':{'type':'string','enum':['target','before','after','completion'],'default':'target'},
             'index':{'type':'integer','minimum':0,'maximum':30,'default':0},'revision':STRING})),
    ('r10_get_timeline','Read one day of the recorded demonstration in the order the person worked: every operation '
     '(with observation_id for before/after/target images), key shortcuts, copied values (what moved by copy and paste; '
     'credential-like copies withheld), speech, and recorded voice. Use it to understand a whole job, then act from the '
     'current screen. Page with next_offset. Read-only; performs no PC action.',
     schema({'day':{'type':'string','minLength':10,'maxLength':10},'start':{'type':'string','minLength':4,'maxLength':8},
             'end':{'type':'string','minLength':4,'maxLength':8},'offset':{'type':'integer','minimum':0,'maximum':100000,'default':0},
             'limit':{'type':'integer','minimum':1,'maximum':200,'default':80}})),
    ('r10_submit_feedback','Persist Codex-observed facts and an execution report in the additive feedback database. '
     'Writes fixed-model 768-dimensional embeddings atomically; never executes PC actions or updates native edge success. '
     'Evidence is executor-reported, not independently verified. Reusing request_id with changed content is rejected.',
     schema({'report':{'type':'object','additionalProperties':False,'properties':{
         'request_id':STRING,'request':STRING,'outcome':{'type':'string','enum':['completed','partial','failed']},
         'executor':{'type':'string','enum':['codex']},'knowledge_revision':STRING,
         'evidence':{'type':'array','minItems':1,'maxItems':20,'items':schema({
             'kind':{'type':'string','enum':['screen','filesystem','tool_result']},
             'reference':STRING,'description':STRING},['kind','reference','description'])},
         'facts':{'type':'array','maxItems':20,'items':schema({
             'subject':STRING,'relation':{'type':'string','enum':['located_at','related_to','described_as']},
             'value':STRING,'scope':STRING,'description':STRING,
             'evidence_indices':{'type':'array','minItems':1,'items':{'type':'integer','minimum':0}}},
             ['subject','relation','value','scope','description','evidence_indices'])},
         **{k:{'type':'array','maxItems':80,'items':STRING} for k in (
             'used_node_ids','used_edge_ids','used_image_ids','agent_inferred_steps','uncertainties')}},
         'required':['request_id','request','outcome','evidence','facts']}},['report'])),
    ('r10_get_feedback','Read an immutable Codex feedback report and its evidence references. '
     'External completion is never native R10 replay success.',schema({'feedback_id':STRING},['feedback_id'])),
]


class KnowledgeMCP:
    def __init__(self,reader):self.reader=reader

    def call(self,name,arguments):
        definition=next((t for t in TOOLS if t[0]==name),None)
        if not definition:raise ValueError('Unknown knowledge tool')
        contract=definition[2]
        if not isinstance(arguments,dict) or set(arguments)-set(contract['properties']):raise ValueError('Unknown arguments')
        if set(contract['required'])-set(arguments):raise ValueError('Missing required argument')
        for key,value in arguments.items():
            prop=contract['properties'][key];kind=prop['type']
            if kind=='string' and not isinstance(value,str):raise ValueError(key+' must be a string')
            if kind=='integer' and (isinstance(value,bool) or not isinstance(value,int)):raise ValueError(key+' must be an integer')
            if kind=='object' and not isinstance(value,dict):raise ValueError(key+' must be an object')
            if 'enum' in prop and value not in prop['enum']:raise ValueError('Invalid '+key)
            if kind=='integer' and (value<prop.get('minimum',value) or value>prop.get('maximum',value)):raise ValueError('Out of range: '+key)
            if kind=='string' and not prop.get('minLength',0)<=len(value)<=prop.get('maxLength',len(value)):raise ValueError('Invalid length: '+key)
        method={'r10_knowledge_status':'status',
                'r10_search_memory':'search','r10_get_procedure':'procedure',
                'r10_get_node':'node','r10_get_evidence':'evidence','r10_get_timeline':'timeline',
                'r10_submit_feedback':'submit_feedback','r10_get_feedback':'get_feedback'}.get(name)
        if name=='r10_prepare_task':
            from .task_review import prepare_task
            result=prepare_task(self.reader,**arguments)
        else:
            result=getattr(self.reader,method)(**arguments)
        if name=='r10_knowledge_status':
            result.update(read_only=False,original_databases_read_only=True,
                          feedback_writable=True,write_scope='feedback.sqlite3 only')
        if name=='r10_get_evidence':
            metadata={k:v for k,v in result.items() if k!='data'}
            return {'content':[{'type':'text','text':json.dumps(metadata,ensure_ascii=False)},
                               {'type':'image','mimeType':result['mimeType'],'data':result['data']}],
                    'structuredContent':metadata,'isError':False}
        return {'content':[{'type':'text','text':json.dumps(result,ensure_ascii=False)}],
                'structuredContent':result,'isError':False}

    def dispatch(self,request):
        identity=request.get('id');method=request.get('method','');params=request.get('params') or {}
        if identity is None:return None  # notifications, including initialized/cancelled
        if not isinstance(params,dict):return {'jsonrpc':'2.0','id':identity,'error':{'code':-32602,'message':'params must be an object'}}
        result=None
        if method=='initialize':
            result={'protocolVersion':'2025-03-26','capabilities':{'tools':{'listChanged':False}},
                    'serverInfo':{'name':'r10-knowledge','version':'1.3.0'},'instructions':GUIDANCE}
        elif method=='ping':result={}
        elif method=='tools/list':
            result={'tools':[{'name':n,'description':d,'inputSchema':s,
                'annotations':{'readOnlyHint':n!='r10_submit_feedback','destructiveHint':False,'idempotentHint':True,'openWorldHint':False}}
                            for n,d,s in TOOLS]}
        elif method=='tools/call':
            try:result=self.call(params.get('name'),params.get('arguments') or {})
            except Exception as exc:result={'content':[{'type':'text','text':str(exc)}],'isError':True}
        elif method in ('resources/list','prompts/list'):result={'resources' if method.startswith('resources') else 'prompts':[]}
        else:return {'jsonrpc':'2.0','id':identity,'error':{'code':-32601,'message':'Method not found'}}
        return {'jsonrpc':'2.0','id':identity,'result':result}

    def serve(self,input_stream=None,output_stream=None):
        source=input_stream or sys.stdin;destination=output_stream or sys.stdout
        for line in source:
            try:
                request=json.loads(line)
                if not isinstance(request,dict):raise ValueError('Request must be an object')
                response=self.dispatch(request)
            except (ValueError,TypeError) as exc:
                response={'jsonrpc':'2.0','id':None,'error':{'code':-32700,'message':str(exc)}}
            if response is not None:
                destination.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+'\n');destination.flush()
