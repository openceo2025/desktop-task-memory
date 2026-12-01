from r10a.organization import organization_notice


def test_running_has_elapsed_time_without_guessing_percent_or_remaining_time():
    view=organization_notice({'state':'running','started_monotonic':10,'detail':'画面を確認中'},now=83)
    assert view['elapsed']=='経過 1分13秒'
    assert view['busy'] and view['detail']=='画面を確認中'
    assert 'percent' not in view


def test_incomplete_never_claims_complete_and_elapsed_freezes():
    view=organization_notice({'state':'deferred','elapsed_seconds':73},now=9999)
    assert '未完了' in view['title']
    assert not view['busy'] and view['elapsed']=='経過 1分13秒'
    assert organization_notice({}) is None
