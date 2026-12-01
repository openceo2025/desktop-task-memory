import copy

from test_business import jobs
from test_supervised_rem import practice
from test_guided_recall import prepare
from test_awake_teaching import demonstrate
from r10a.recording_report import recording_detail,recording_origin,teaching_notice


def test_historical_recording_error_is_dated_and_does_not_request_repeating_current_teaching():
    session={'started_at':'2026-10-17T08:52:12+00:00','recording_errors':29,
             'detail':'今回の作業をもう一度記録してください。'}
    original=copy.deepcopy(session)
    text=recording_detail(session)
    assert '10/17' in text and '29件' in text and '今回の作業をもう一度' not in text
    assert session==original


def test_teaching_errors_do_not_modify_an_inactive_historical_recording(practice):
    c,j=practice;prepare(c);c.running=True
    c.recording_session.update(recording_errors=29,state='deferred',started_at='2026-10-17T08:52:12+00:00')
    old=copy.deepcopy(c.recording_session)
    c.teaching.begin('Next',None,lambda:None)
    c._recording_diagnostic('recording_gap',{'reason':'before_frame_missing_or_stale','primitive':'click_left'})
    result=c.teaching.finish()
    assert c.recording_session==old
    assert len(result['errors'])==1
    event=c.store.list_events(kind='recording_gap')[0]
    assert event['payload']['teaching_id']==result['id']
    assert '記録エラー 1件' in teaching_notice(result)
    c._recording_diagnostic('recording_error',{'reason':'capture_failed_outside_recording'})
    assert c.recording_session==old


def test_teaching_summary_and_organization_distinguish_new_saved_actions_from_old_errors(practice):
    c,j=practice;prepare(c);c.running=True
    c.recording_session.update(recording_errors=29,state='deferred',started_at='2026-10-17T08:52:12+00:00')
    c.teaching.begin('Next',None,lambda:None)
    demonstrate(c,j.scenes['Home'],j.scenes['Alpha'])
    result=c.teaching.finish()
    assert result['evidence']=={'actions':1,'moves':0,'missing_before':0,'missing_crop':0,'missing_after':0}
    assert '1操作' in teaching_notice(result) and '記録エラー0件' in teaching_notice(result)
    c._organization_result()
    detail=c.organization['detail']
    assert '直近の実演を保存済み' in detail and '10/17' in detail and '29件' in detail
    # The report survives restart without opening or changing source recordings.
    from r10a.awake_teaching import AwakeTeaching
    assert AwakeTeaching(c).snapshot()['evidence']==result['evidence']
    assert c.snapshot()['memory_teaching']['id']==result['id']


def test_incomplete_teaching_reports_real_result_gap_instead_of_a_clean_receipt(practice):
    c,j=practice;prepare(c);c.running=True
    c.teaching.begin('Next',None,lambda:None)
    demonstrate(c,j.scenes['Home'],None)
    result=c.teaching.finish()
    assert result['evidence']['missing_after']==1
    assert '結果画像 1件が不足' in teaching_notice(result)
    assert '記録エラー0件' not in teaching_notice(result)
