"""Read a complete nightly generation through the existing knowledge tools."""
import json
import math

from .knowledge_schema import digest
from .nightly_index import _checked_vector, index_packet, read_generation_index, visible_dates


def search(reader, doc, revision, query, limit, mode, access):
    from .embedding import LocalEmbedder, MODEL_ID
    from .knowledge_reader import GUIDANCE, visible_text
    from .text_features import lexical_vector

    semantic = mode == 'semantic'
    projections = reader._nightly_verification(doc,revision)
    concepts = {c['id']:c for table in ('abstractions','claims') for c in doc.get(table,[])}
    if semantic:
        embedder = reader.embedder or LocalEmbedder(timeout=20)
        if embedder.model_id!=MODEL_ID or embedder.dimension!=768:
            raise ValueError('R10 semantic knowledge requires the fixed 768-dimensional model identity')
        try:
            vector = embedder.encode(text=query)
        except Exception as error:
            return {'state':'semantic_unavailable','reason':str(error),'candidates':[],'recent_recording':access}
        if len(vector)!=768 or not all(math.isfinite(v) for v in vector):
            raise ValueError('Invalid query vector')
        norm = math.sqrt(sum(v*v for v in vector))
        if norm<1e-12:
            raise ValueError('Zero query vector')
        vector = [v/norm for v in vector]
        routes = [(row['node_id'],_checked_vector(row),row['text'])
                  for row in read_generation_index(reader.root,projections,routes=True)]
        concept_views = [(row['node_id'],_checked_vector(row),row['text'])
                         for row in read_generation_index(reader.root,projections,routes=False)]
    else:
        vector = lexical_vector(query)
        routes = [(key,lexical_vector(value),value) for key,value in index_packet(doc).items()]
        concept_views = [(key,lexical_vector(c.get('description',c.get('text',''))),'') for key,c in concepts.items()]

    def rank(views, threshold):
        ranked = {}
        for owner, values, text in views:
            score = max(-1., min(1., sum(a*b for a,b in zip(vector,values))))
            if score>threshold and (owner not in ranked or score>ranked[owner][0]):
                ranked[owner] = (score,text)
        return ranked

    route_scores = rank(routes,.01 if not semantic else 0.)
    route_labels = {owner:text for owner,_,text in routes}
    concept_scores = rank(concept_views,.01 if not semantic else 0.)
    procedures = {p['id']:p for p in doc['procedures']}
    occurrence_scores = {key:score for key,score in route_scores.items() if key not in procedures}
    direct = {key:value[0] for key,value in route_scores.items() if key in procedures}
    skill_routes = {cid:c.get('procedure_ids',[]) for cid,c in concepts.items() if c.get('level')=='skill'}
    matched = []
    for cid,(score,_) in concept_scores.items():
        c = concepts[cid]
        refs = skill_routes.get(cid,[])
        if c.get('level')=='job':
            refs = list(dict.fromkeys(pid for call in c.get('calls',[]) for pid in skill_routes.get(call['skill_id'],[])))
        matched.append({'id':cid,'version':c['version'],'level':c.get('level','claim'),
                        'description':c.get('description',c.get('text','')),'similarity':score,
                        'scope':c.get('scope',{}),'lifecycle':c.get('lifecycle','active'),
                        'epistemic_status':c.get('epistemic_status'),'provenance_kind':c.get('provenance_kind'),
                        'procedure_ids':refs,'hypothesis_is_not_execution_authorization':True})
        for pid in refs:
            direct[pid] = max(score,direct.get(pid,0.))
    matches = []
    requested_dates = visible_dates(query)
    best_score = max(direct.values(),default=0.)

    def route_order(item):
        pid,score = item
        matches_date = (score>=best_score-.12 and requested_dates
                        and requested_dates<=visible_dates(route_labels.get(pid,'')))
        return not matches_date,-score,pid

    for pid, score in sorted(direct.items(),key=route_order)[:limit]:
        p = procedures[pid]
        task = p['task']
        entries = sorted(p['entries'],key=lambda entry:-len(entry['source_observation_ids']))
        if not entries:
            continue
        entry_index = max(range(len(entries)),key=lambda i:max(
            (occurrence_scores[oid][0] for oid in entries[i]['occurrence_ids'] if oid in occurrence_scores),default=-2))
        label = visible_text(task.get('label'),700) or visible_text(route_labels.get(pid),700)
        matches.append({'procedure_id':pid,'task_id':p['task_id'],'label':label,
                        'entities':task.get('entities',{}),'effects':task.get('effects',[]),'status':p['status'],
                        'similarity':score,'recommended_entry_index':entry_index,'entry_count':len(entries),
                        'matched_observation_ids':entries[entry_index]['source_observation_ids'][:3],
                        'max_recorded_steps':len(entries[0]['source_observation_ids'])})
    for result in matches:
        count,rows = reader._archived_routes_page(revision,result['procedure_id'],0,8)
        result['archived_routes'] = [row['procedure_id'] for row in rows]
        result['archived_route_count'] = count
    top = sorted(occurrence_scores,key=lambda oid:(-occurrence_scores[oid][0],oid))[:limit]
    kept = {row['id']:row for row in doc['occurrences'] if row['id'] in top}
    candidates = []
    for oid in top:
        row = kept[oid]
        reader._check_occurrence(row)
        score,text = occurrence_scores[oid]
        candidates.append({'node_id':row['source_node_id'],'observation_id':row['source_observation_id'],
            'similarity':score,'semantic_hint':visible_text(text,700),'layer':'published',
            'operation':reader._node(row['node'],row['observation'],layer='published',occurrence_id=oid)})
    facts = reader.feedback_store().search(query,mode,vector,limit)
    return {'state':'candidates' if matches or candidates or matched or facts else 'no_match','query':query,
            'knowledge_revision':revision,'retrieval':{'mode':mode,'index_scope':'published_nightly',
                'model_id':MODEL_ID if semantic else None,'dimension':768 if semantic else None,
                'is_success_probability':False},
            'procedures':matches,'candidates':candidates,'facts':facts,
            'concepts':sorted(matched,key=lambda c:(-c['similarity'],c['id']))[:limit],
            'recent_recording':access,'guidance':GUIDANCE}


def archived_observations(root, archive, ids):
    from .knowledge_reader import readonly
    from .nightly_memory import local_references

    if not ids:
        return {}
    with readonly(root/'memory.sqlite3') as db:
        rows = db.execute('''SELECT o.id,o.data,n.data AS node FROM observations o
            JOIN nodes n ON n.id=json_extract(o.data,'$.node_id')
            WHERE o.id IN (SELECT value FROM json_each(?))''',(json.dumps(ids),)).fetchall()
    records = {}
    for row in rows:
        node, observation = local_references(root,[json.loads(row['node']),json.loads(row['data'])])
        if digest([node,observation]) != archive['cold_contracts'].get(row['id']):
            raise ValueError('Archived observation has changed; it cannot be read as this generation')
        records[row['id']] = (node,observation)
    if records.keys()!=set(ids):
        raise ValueError('Archived observation is missing from this recording')
    return records
