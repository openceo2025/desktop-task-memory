"""Evidence-backed semantic abstractions, orthogonal to physical procedures."""
from .knowledge_schema import clone, digest

VERSION = 'knowledge-v2'
PROCESSOR = 'skill-induction-v6'
RELATIONS = {'calls', 'realizes', 'describes', 'supports', 'contradicts',
             'resume_candidate', 'external_change', 'planned_transition'}


def as_v2(document):
    result = clone(document)
    result['schema_version'] = VERSION
    for table in ('abstractions', 'claims', 'relations', 'physical_fields'):
        result.setdefault(table, [])
    return result


def validate_abstractions(document):
    sources = set(document['source_manifest']['observation_ids'])
    procedures = {p['id']: p for p in document['procedures']}
    concepts = {}; claims = {}
    for table, target in (('abstractions', concepts), ('claims', claims)):
        for row in document.get(table, []):
            if row['id'] in target or not isinstance(row.get('version'), int) or row['version'] < 1:
                raise ValueError('Invalid concept identity/version')
            if not set(row.get('source_observation_ids', [])) <= sources:
                raise ValueError('Concept cites unavailable evidence')
            if row.get('example_only'):
                raise ValueError('Example is not observed knowledge')
            target[row['id']] = row
    for claim in claims.values():
        if claim.get('provenance_kind') not in ('model_inferred', 'user_reported', 'observed_fact', 'executor_reported'):
            raise ValueError('Unknown claim provenance')
        if claim.get('epistemic_status') not in ('proposed', 'supported', 'unresolved', 'contradicted'):
            raise ValueError('Unknown claim status')
        if claim.get('lifecycle') not in ('active', 'superseded', 'retracted'):
            raise ValueError('Unknown claim lifecycle')
        if claim.get('execution_permission', False):
            raise ValueError('A claim cannot authorize physical input')
        if not str(claim.get('text', '')).strip():
            raise ValueError('Empty claim')
        if not (set(claim.get('counterexamples',[]))|set(claim.get('support_observation_ids',[])))<=sources:
            raise ValueError('Claim has unknown support or counterexample')
    for concept in concepts.values():
        if concept.get('level') not in ('skill', 'job') or not concept.get('description', '').strip():
            raise ValueError('Unknown abstraction level or empty description')
        if concept.get('execution_eligibility') not in ('grounded', 'unbound', 'suspended'):
            raise ValueError('Unknown execution eligibility')
        if concept.get('evidence_tier')=='aggregate_only' and concept['execution_eligibility']=='grounded':
            raise ValueError('An experience aggregate cannot authorize input')
        summary=concept.get('experience_summary')
        if summary and (summary.get('execution_permission') is not False or
                any(not isinstance(summary.get(k),int) or summary[k]<0 for k in ('archived_observed_examples','archived_executions'))):
            raise ValueError('Invalid non-executable experience summary')
        if not set(concept.get('claim_ids', [])) <= claims.keys():
            raise ValueError('Missing claim')
        if not concept.get('scope') or not isinstance(concept['scope'], dict):
            raise ValueError('An abstraction needs explicit scope')
        refs = concept.get('procedure_ids', [])
        for ref in refs:
            if ref not in procedures:
                raise ValueError('Missing physical realization')
            if not set(procedures[ref]['source_observation_ids']) <= set(concept['source_observation_ids']):
                raise ValueError('Realization is outside concept evidence')
        if concept['level'] == 'skill' and concept['execution_eligibility'] == 'grounded' and not refs:
            raise ValueError('A grounded skill needs a witnessed realization')
        if concept.get('semantic_status')=='evidence_bound':
            from .skill_effects import verified_concept
            effect=concept.get('effect_contract',{})
            if (effect.get('schema')!='witnessed-effect-v1' or not effect.get('witnessed_postcondition')
                    or not effect.get('precondition_did_not_hold') or not concept.get('realizations')):
                raise ValueError('Missing witnessed effect contract')
            if concept['execution_eligibility']=='grounded' and not effect.get('context',{}).get('identified'):
                raise ValueError('A grounded skill lacks visual context identity')
            if any(r['procedure_id'] not in refs or not set(r['source_observation_ids'])<=set(concept['source_observation_ids'])
                   for r in concept['realizations']):raise ValueError('Realization outside effect evidence')
            # The authoritative executable description cannot be a free-form
            # model interpretation substituted after evidence validation.
            effect=concept['effect_contract']
            generalized=effect['description']
            for parameter in concept.get('inputs',[]):
                for value in sorted(parameter.get('observed_values',[]),key=len,reverse=True):
                    if value:generalized=generalized.replace(value,'指定値')
            if concept['description'] not in (effect['description'],generalized):
                raise ValueError('Executable description is not the witnessed effect')
            if any(h.get('status')!='unverified' or h.get('execution_permission',False)
                   for h in concept.get('hypothesis_descriptions',[])):
                raise ValueError('A generated hypothesis cannot authorize a skill')
        if concept.get('job_support'):
            from .skill_jobs import verified_job
            if not verified_job(concept):raise ValueError('Unsupported job connection')
            for link in concept['job_support']['links']:
                if not set(link.get('source_observation_ids',[]))<=set(concept['source_observation_ids']):
                    raise ValueError('Job connection outside observed evidence')
        for call in concept.get('calls', []):
            child = concepts.get(call.get('skill_id'))
            if child is None or child['version'] != call.get('version'):
                raise ValueError('Missing or changed child skill')
        for parameter in concept.get('inputs', []):
            if parameter.get('type') not in ('string', 'date', 'time', 'number', 'observed_entity_ref'):
                raise ValueError('Unknown parameter type')
            if not parameter.get('binding_source'):
                raise ValueError('Parameter lacks value source')
    def visit(key, stack):
        if key in stack:
            raise ValueError('Cyclic abstraction calls')
        if len(stack) > 8:
            raise ValueError('Abstraction nesting is too deep')
        for call in concepts[key].get('calls', []):
            visit(call['skill_id'], stack | {key})
    for key in concepts:
        visit(key, set())
    ids = set(concepts) | set(claims) | set(procedures)
    for relation in document.get('relations', []):
        if relation.get('kind') not in RELATIONS or relation.get('source') not in ids or relation.get('target') not in ids:
            raise ValueError('Invalid typed relation')
        if not set(relation.get('source_observation_ids', [])) <= sources:
            raise ValueError('Relation has unknown evidence')
    for field in document.get('physical_fields', []):
        if not set(field.get('source_observation_ids', [])) <= sources:
            raise ValueError('Physical input has unknown evidence')
        if field.get('replay_method') != 'observed_physical_sequence':
            raise ValueError('Physical input method must remain physical')
        # Every role-bound field version is checked, not only the first one.
        if str(field.get('schema','')).startswith('field-role-bindings-'):
            from .field_roles import typed_value
            if (not field.get('role') or field.get('value_type') not in ('string','time','date','number')
                    or typed_value(field.get('value'),field['value_type']) is None
                    or not field.get('value_provenance',{}).get('image_sha256')
                    or not set(field.get('replay_observation_ids',[]))<=sources):
                raise ValueError('Invalid role-bound physical field evidence')
    from .hypothesis_feedback import validate_feedback
    validate_feedback(document,concepts,sources)
    return document


def scope_matches(recorded, requested):
    """Unknown is not a wildcard for a requested concrete identity."""
    return all(value in ('', None, 'unknown') or recorded.get(key) == value
               for key, value in requested.items())


def revise(old, content):
    """Versions change only when concept content changes, excluding receipts."""
    if old:
        # Execution annotations have their own evidence/revision history. A
        # counter must not invalidate a paused physical contract or child call.
        annotations={'version','execution_hypothesis_ids','experience_summary'}
        before = {k:v for k,v in old.items() if k not in annotations}
        after = {k:v for k,v in content.items() if k not in annotations}
        content['version'] = old['version'] + int(digest(before) != digest(after))
    else:
        content['version'] = 1
    return content
