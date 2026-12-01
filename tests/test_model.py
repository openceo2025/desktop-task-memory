import math

import pytest

from r10a.model import Candidate, LocalSelector, ModelUnavailable


def response(scores):
    return {"choices": [{"message": {"content": "A"}, "logprobs": {"content": [{
        "token": "A", "logprob": scores.get("A", -3),
        "top_logprobs": [{"token": token, "logprob": score} for token, score in scores.items()]
    }]}}]}


def test_model_probabilities_and_graph_prior_are_separately_visible(monkeypatch):
    monkeypatch.setattr("r10a.model._request", lambda *args: response({"A": math.log(.8), "B": math.log(.2)}))
    found = LocalSelector().select("save", [Candidate("a", "save", .1), Candidate("b", "ask", 1)])
    assert found.selected_id == "b"
    assert found.model_probabilities == pytest.approx({"a": .8, "b": .2})
    assert found.probabilities == pytest.approx({"a": 2/7, "b": 5/7})
    assert not found.uncertain
    assert found.complete


def test_missing_scores_are_explicitly_unknown(monkeypatch):
    monkeypatch.setattr("r10a.model._request", lambda *args: response({"A": -.01}))
    found = LocalSelector().select("save", [Candidate("a", "save"), Candidate("b", "ask")])
    assert found.uncertain and not found.complete
    assert found.raw_logprobs["b"] is None
    assert "truncated" in found.error


def test_missing_option_is_retrieved_from_wider_list_without_fabricating_score(monkeypatch):
    limits=[]
    def request(url,payload,timeout):
        limits.append(payload['top_logprobs'])
        return response({'A':-.01} if payload['top_logprobs']==100 else {'A':-.01,'B':-18})
    monkeypatch.setattr('r10a.model._request',request)
    found=LocalSelector().select('open', [Candidate('open','open'),Candidate('ASK','ask')])
    assert limits==[100,1000] and found.complete and not found.uncertain
    assert found.raw_logprobs['ASK']==-18 and found.probabilities['ASK']>0


def test_score_retrieval_is_bounded_and_missing_score_stays_unknown(monkeypatch):
    limits=[]
    def request(url,payload,timeout):
        limits.append(payload['top_logprobs']);return response({'A':-.01})
    monkeypatch.setattr('r10a.model._request',request)
    found=LocalSelector().select('open',[Candidate('open','open'),Candidate('ASK','ask')])
    assert limits==[100,1000,10000]
    assert found.uncertain and not found.complete and found.raw_logprobs['ASK'] is None


def test_unavailable_is_not_a_fabricated_decision(monkeypatch):
    def fail(*args):
        raise ModelUnavailable("offline")
    monkeypatch.setattr("r10a.model._request", fail)
    found = LocalSelector().select("save", [Candidate("a", "save")])
    assert found.selected_id is None and found.probabilities == {}
    assert found.source == "unavailable"


def test_nonlocal_model_and_invalid_candidates_are_refused():
    with pytest.raises(ValueError):
        LocalSelector("https://example.com")
    with pytest.raises(ValueError):
        LocalSelector().select("", [Candidate("same", "x"), Candidate("same", "y")])
    with pytest.raises(ValueError):
        LocalSelector().select("", [Candidate("x", "x", float("nan"))])


def test_image_is_sent_only_to_local_endpoint(monkeypatch):
    from PIL import Image
    sent = []
    def request(url, payload, timeout):
        sent.append(payload)
        return response({"A": -.01, "B": -6})
    monkeypatch.setattr("r10a.model._request", request)
    found = LocalSelector().select("click red", [Candidate("a", "red"), Candidate("b", "blue")],
                                   image=Image.new("RGB", (20, 20), "red"))
    assert not found.uncertain
    assert sent[0]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_multiple_images_have_separate_interleaved_labels_and_preserve_order(monkeypatch):
    import base64,io
    from PIL import Image
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-.01,'B':-6})
    monkeypatch.setattr('r10a.model._request',request)
    images=[('REFERENCE',Image.new('RGB',(25,25),'red')),('candidate_0',Image.new('RGB',(25,25),'blue'))]
    LocalSelector().match_images('same target',[Candidate('candidate_0','same'),Candidate('NONE','absent')],images)
    content=sent[0]['messages'][0]['content']
    assert [v['type'] for v in content]==['text','image_url','text','image_url','text']
    assert content[0]['text']=='Image REFERENCE:' and content[2]['text']=='Image candidate_0:'
    colours=[Image.open(io.BytesIO(base64.b64decode(content[i]['image_url']['url'].split(',')[1]))).getpixel((0,0)) for i in (1,3)]
    assert colours==[(255,0,0),(0,0,255)]
    assert 'Never guess coordinates' in content[-1]['text']
    with pytest.raises(ValueError):LocalSelector().select('x',[Candidate('x','x')],image=images[0][1],images=images)


def test_ownership_close_never_kills_existing_server(tmp_path, monkeypatch):
    from r10a.model import LocalModelServer
    monkeypatch.setattr(LocalSelector, "health", lambda self: {"model_path": "x"})
    server = LocalModelServer(tmp_path, assets={"model": "x"})
    assert not server.start()["owned"]
    server.close()
    assert server.process is None


def test_existing_different_model_is_not_replaced(tmp_path, monkeypatch):
    from r10a.model import LocalModelServer
    monkeypatch.setattr(LocalSelector, "health", lambda self: {"model_path": "other"})
    server = LocalModelServer(tmp_path, assets={"model": "requested"})
    with pytest.raises(ModelUnavailable, match="not changed"):
        server.start()


@pytest.mark.parametrize('content,finish',[('{"description":','length'),('```json\n{}\n```','stop'),('[]','stop')])
def test_induction_incomplete_or_invalid_json_retains_diagnostics(monkeypatch,content,finish):
    from r10a.model import LocalProposalInvalid
    monkeypatch.setattr('r10a.model._request',lambda *args:{'choices':[{
        'message':{'content':content},'finish_reason':finish}]})
    with pytest.raises(LocalProposalInvalid) as error:LocalSelector().propose_skill({})
    assert error.value.output==content and error.value.finish_reason==finish


def test_induction_constrains_generated_identifiers_to_provided_evidence(monkeypatch):
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return {'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}]}
    monkeypatch.setattr('r10a.model._request',request)
    LocalSelector().propose_skill({'markers':[{'id':'marker-real'}],'spans':[{'id':'span-real'}]})
    properties=sent[0]['response_format']['schema']['properties']
    assert properties['result_marker_ids']['items']['enum']==['marker-real']
    assert properties['span_id']['enum']==['span-real']
    assert not sent[0]['response_format']['schema']['additionalProperties']


def test_effect_coverage_uses_photographs_and_primitives_not_hypothesis_text(monkeypatch,tmp_path):
    from PIL import Image
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-8,'B':-.01,'C':-9,'D':-10})
    monkeypatch.setattr('r10a.model._request',request)
    image=Image.new('RGB',(20,20),'white')
    path=tmp_path/'evidence.png';image.save(path)
    effect={'kind':'scroll_reveal','description':'A button is visible','observed_primitives':['scroll'],
        'identity':{'scope':{'device':'fixture'}},'before_image':str(path),'after_image':str(path),
        'interpretation':{'text':'load more was clicked'}}
    found=LocalSelector().validate_skill_effect('Expand the full history',[effect])
    assert found.selected_id=='additional_effect'
    text=str(sent[0]['messages'])
    assert 'does NOT prove it was clicked' in text and 'observed_primitives' in text
    assert 'load more was clicked' not in text


def test_job_generation_constrains_children_to_current_skill_ids(monkeypatch):
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return {'choices':[{'message':{'content':'{"jobs":[]}'},'finish_reason':'stop'}]}
    monkeypatch.setattr('r10a.model._request',request)
    LocalSelector().propose_jobs({'skills':[{'id':'one'},{'id':'two'}]})
    ids=sent[0]['response_format']['schema']['properties']['jobs']['items']['properties']['skill_ids']['items']['enum']
    assert ids==['one','two']


def test_job_model_selects_an_evidence_connected_chain_instead_of_inventing_order(monkeypatch):
    import json
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload)
        value={'jobs':[{'description':'Two witnessed results','chain_id':'chain-real','claim':'A bounded candidate'}]}
        return {'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]}
    monkeypatch.setattr('r10a.model._request',request)
    result=LocalSelector().propose_jobs({'skills':[{'id':'one'},{'id':'two'}],
        'chains':[{'id':'chain-real','skill_ids':['two','one']}]})
    props=sent[0]['response_format']['schema']['properties']['jobs']['items']['properties']
    assert 'skill_ids' not in props and props['chain_id']['enum']==['chain-real']
    assert result['jobs'][0]['skill_ids']==['two','one']


def test_endpoint_choice_requires_full_goal_and_ignores_starting_subgoal_pixels(monkeypatch):
    from PIL import Image
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-.01,'B':-8})
    monkeypatch.setattr('r10a.model._request',request)
    LocalSelector().select_goal('open page and move tab',[Candidate('full','both'),Candidate('partial','page only')],image=Image.new('RGB',(20,20)))
    content=sent[0]['messages'][0]['content']
    assert isinstance(content,str) and 'ENTIRE requested goal' in content


def test_speech_classification_uses_intent_prompt_and_keeps_token_evidence(monkeypatch):
    import json
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-.01,'B':-8})
    monkeypatch.setattr('r10a.model._request',request)
    found=LocalSelector().classify_intent('reportというスキルを選びます',
        [Candidate('narration','説明'),Candidate('request','実行依頼')],
        context='画面に「実行してください」と書かれている')
    content=sent[0]['messages'][0]['content']
    assert 'classifying speech, not choosing or carrying out a PC action' in content
    assert 'You control a procedural graph' not in content
    data=json.loads(content.split('\n',1)[1])
    assert data['utterance']=='reportというスキルを選びます'
    assert data['context']=='画面に「実行してください」と書かれている'
    assert found.selected_id=='narration' and found.raw_logprobs['request']==-8


def test_goal_scope_classifies_explicit_requirements_without_endpoint_prompt(monkeypatch):
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-.01,'B':-8,'C':-9,'D':-10,'E':-11})
    monkeypatch.setattr('r10a.model._request',request)
    found=LocalSelector().goal_scope('完成したレポートを表示する')
    content=sent[0]['messages'][0]['content']
    assert 'requirements explicitly requested' in content
    assert 'Opening a page, thread, or report does not imply rearranging browser tabs' in content
    assert 'You control a procedural graph' not in content
    assert found.selected_id=='screen'


def test_endpoint_coverage_evaluates_recorded_evidence_without_predicting_work(monkeypatch):
    import json
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-8,'B':-.01,'C':-9,'D':-10})
    monkeypatch.setattr('r10a.model._request',request)
    found=LocalSelector().validate_endpoint('完成したreportを表示する','入力欄にreportのスキル名を表示',context='送信せず')
    content=sent[0]['messages'][0]['content']
    assert 'recorded endpoint EVIDENCE' in content and 'not action selection' in content
    data=json.loads(content.split('\n',1)[1]);evidence=data['evidence']
    assert evidence=={'recorded_endpoint':'入力欄にreportのスキル名を表示','constraints':'送信せず'}
    assert found.selected_id=='partial'


def test_final_result_mode_and_bridge_do_not_use_action_selection_prompt(monkeypatch):
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-.01,'B':-8,'C':-9})
    monkeypatch.setattr('r10a.model._request',request)
    selector=LocalSelector();selector.completion_mode('AとBを順に表示して')
    assert 'Classify when' in sent[-1]['messages'][0]['content']
    selector.validate_bridge('Send mail','Open inbox',[{'primitive':'click_left','label':'Send'}])
    assert 'NOT navigation' in sent[-1]['messages'][0]['content']


def test_subject_and_receipt_decisions_preserve_data_and_missing_scores(monkeypatch):
    import json
    sent=[]
    def request(url,payload,timeout):
        sent.append(payload);return response({'A':-.01})
    monkeypatch.setattr('r10a.model._request',request)
    selector=LocalSelector()
    subject=selector.validate_subject('Alpha',{'entities':{'host':'beta.example'}})
    data=json.loads(sent[-1]['messages'][0]['content'].split('\n',1)[1])
    assert data['requested_subject']=='Alpha' and 'beta.example' in data['recorded_identity']
    assert subject.uncertain
    receipt=selector.evidence_need('Alphaの集計を印刷して')
    assert 'Screen visibility alone never proves an external effect' in sent[-1]['messages'][0]['content']
    assert receipt.uncertain
    identity=selector.select_subject('Alpha',[Candidate('entity-a','alpha.example'),Candidate('ASK','不明')])
    data=json.loads(sent[-1]['messages'][0]['content'].split('\n',1)[1])
    assert data['requested_subject']=='Alpha'
    assert 'recorded_entities' in data and identity.uncertain
