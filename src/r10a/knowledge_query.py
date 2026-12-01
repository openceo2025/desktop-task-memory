"""Read one committed knowledge revision for bounded local-model decisions."""
from .procedure_compiler import compile_tasks,KnowledgeContractError


def load_active(knowledge_store,passive,cancel=lambda:None,task_ids=None):
    cancel();revision=knowledge_store.active_revision()
    records=passive.observations()
    if not revision:
        return {'revision_id':'','tasks':{},'records':records,
                'diagnostics':[{'state':'knowledge_unavailable','reason':'記録の整理がまだ完了していません。'}]}
    document=knowledge_store.read_revision(revision);cancel()
    if not document or document.get('revision_id')!=revision:
        raise KnowledgeContractError('有効な整理済み知識の版を読み取れません。')
    if task_ids is not None:
        wanted=set(task_ids)
        document['procedures']=[p for p in document.get('procedures',[]) if p['task_id'] in wanted]
    tasks,diagnostics=compile_tasks(document,records,cancel)
    from .business_values import enrich_variables
    for task in tasks.values():enrich_variables(task,records,passive,cancel)
    return {'revision_id':revision,'tasks':tasks,'records':records,'diagnostics':diagnostics}


def decision_summary(task):
    """Small evidence packet: no raw frames, full history or free-form recipe."""
    knowledge=task.get('knowledge')
    if not knowledge:return {}
    occurrences=knowledge['occurrences']
    return {'knowledge_revision':knowledge['revision_id'],
            'procedure_id':knowledge['procedure_id'],
            'entry_count':len(task['entries']),
            'operation_counts':sorted({len(entry['indices']) for entry in task['entries']}),
            'action_families':len({o.get('family_id') for o in occurrences.values()}),
            'proof_kind':task.get('proof_kind','visible_result')}
