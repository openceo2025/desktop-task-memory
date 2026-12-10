from tools.audit_nightly import check_witness


def test_company_audit_checks_final_page_order_and_field_witnesses():
    ids = [f'operation-{i}' for i in range(13)]
    start = {'role':'start_time','value_type':'time','commit_observation_id':ids[4],
             'value_evidence_sha256':'a'*64}
    end = {'role':'end_time','value_type':'time','commit_observation_id':ids[8],
           'value_evidence_sha256':'b'*64}
    case = {'expected_steps':ids,'entities':{'person':'A','date':'2026-12-01'},
            'bindings':[start,end],'result_sha256':'c'*64}
    result_available = False
    fields = [start,end]
    entities = case['entities']
    requested = []

    def call(tool, **args):
        if tool=='r10_get_evidence':
            requested.append(args['observation_id'])
            return {**args,'historical':True,'knowledge_revision':'current','sha256':'c'*64}
        offset = args['offset']
        return {'knowledge_revision':'current','total_steps':13,'next_offset':12 if offset==0 else None,
                'steps':[{'observation_id':oid,'evidence':{'after':{'available':oid!=ids[-1] or result_available}}}
                         for oid in ids[offset:offset+12]],'physical_fields':fields,'entities':entities}

    row = {'procedure_id':'time','recommended_entry_index':0}
    assert check_witness(call,row,'current',case)==(True,True,False)
    assert not requested
    result_available = True
    assert check_witness(call,row,'current',case)==(True,True,True)
    assert requested==[ids[-1]]
    fields = [{**start,'role':'end_time'},{**end,'role':'start_time'}]
    assert check_witness(call,row,'current',case)==(True,False,True)
    entities = {'person':'B','date':'2026-12-01'}
    assert check_witness(call,row,'current',case)==(False,False,False)
