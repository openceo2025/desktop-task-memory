import sys
import pytest
from r10a.emergency import EmergencyPanel,event_api
from types import SimpleNamespace


@pytest.mark.skipif(sys.platform!='win32',reason='Windows named-event contract')
def test_stop_event_works_without_a_file_or_a_main_ui(tmp_path):
    panel=EmergencyPanel(tmp_path)
    kernel=event_api()
    panel.handle=kernel.CreateEventW(None,True,False,panel.event_name)
    other=kernel.OpenEventW(0x100002,False,panel.event_name)
    try:
        assert panel.handle and other and not panel.requested()
        kernel.SetEvent(other)
        assert panel.requested() and not panel.stop_path.exists()
        panel.clear()
        assert not panel.requested()
    finally:
        kernel.CloseHandle(other);panel.close()


@pytest.mark.skipif(sys.platform!='win32',reason='Windows stop latch startup')
def test_new_session_clears_old_stop_but_keeps_a_stop_pressed_during_startup(tmp_path,monkeypatch):
    panel=EmergencyPanel(tmp_path);panel.stop_path.touch();checks=[]
    def launch(*a,**kw):
        checks.append(not panel.stop_path.exists())
        panel.stop_path.touch()  # A new stop after the panel becomes usable.
        return SimpleNamespace(wait=lambda timeout:None)
    monkeypatch.setattr('r10a.emergency.subprocess.Popen',launch)
    try:
        panel.start()
        assert checks==[True] and panel.requested()
    finally:panel.close()
