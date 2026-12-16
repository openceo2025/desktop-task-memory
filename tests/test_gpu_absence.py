"""R10 without its GPU: an external GPU unplugged (a meeting) or plugged back.

Recording and the CPU-only embedder never need the GPU. The local LLM waits for
it: learning that can wait is deferred, a request may start the same model on
the CPU, and a returned GPU takes the model back without restarting R10.
Everything here is synthetic: no nvidia-smi, no llama.cpp, no PC input.
"""
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from r10a import controller as controller_module
from r10a.controller import Controller
from r10a.demo import screen
from r10a.interaction import Intent
from r10a.model import GPUUnavailable, LocalModelServer, LocalSelector, ModelUnavailable, gpu_status
from r10a.native import ReplayDriver
from r10a.readiness import readiness
from test_pet_adapter import make_adapter


def smi(stdout='', code=0, error=None):
    def run(*args, **kwargs):
        if error:
            raise error
        return SimpleNamespace(returncode=code, stdout=stdout)
    return run


def test_gpu_check_names_an_unplugged_busy_or_present_gpu():
    assert gpu_status(smi('12288, 10000, 3\n')) == (True, '')
    assert gpu_status(smi('', code=6))[1].startswith('グラボが見つかりません')
    assert gpu_status(smi(error=FileNotFoundError('nvidia-smi')))[1].startswith('グラボが見つかりません')
    ok, reason = gpu_status(smi('12288, 1500, 3\n'))
    assert not ok and '空き1500MiB' in reason
    assert not gpu_status(smi('garbage'))[0]


def assets(tmp_path):
    for name in ('llama.exe', 'model.gguf', 'mmproj.gguf'):
        (tmp_path / name).write_bytes(b'x' * 1024)
    return {'executable': str(tmp_path / 'llama.exe'), 'model': str(tmp_path / 'model.gguf'),
            'mmproj': str(tmp_path / 'mmproj.gguf')}


class FakeProcess:
    def __init__(self, exits=False):
        self.pid, self.exits, self.killed = 4242, exits, False

    def poll(self):
        return 1 if self.exits or self.killed else None

    def terminate(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


def test_gpu_server_does_not_start_without_a_gpu(tmp_path, monkeypatch):
    def down(self):
        raise ModelUnavailable('no server')
    monkeypatch.setattr(LocalSelector, 'health', down)
    server = LocalModelServer(tmp_path / 'gpu', assets=assets(tmp_path),
                              gpu_check=lambda: (False, 'グラボが見つかりません（外れている可能性があります）'))
    with pytest.raises(GPUUnavailable, match='外れている'):
        server.start(timeout=1)
    assert server.process is None


def test_cpu_server_runs_the_same_model_without_cuda_and_falls_back_to_the_cpu_build(tmp_path, monkeypatch):
    found = assets(tmp_path)
    launched = []
    def popen(command, **kwargs):
        launched.append((command, kwargs.get('env') or {}))
        return FakeProcess(exits=len(launched) == 1)   # the configured build cannot run here
    up = {'value': False}
    def health(self):
        if not up['value']:
            up['value'] = len(launched) == 2
            raise ModelUnavailable('starting')
        return {'model_path': found['model']}
    monkeypatch.setattr('r10a.model.subprocess.Popen', popen)
    monkeypatch.setattr(LocalSelector, 'health', health)
    cpu_build = str(tmp_path / 'cpu-llama.exe')
    server = LocalModelServer(tmp_path / 'cpu', port=8096, context=8192, assets=found, device='cpu',
                              memory=lambda: 16 * 2**30, fallback_executable=cpu_build,
                              gpu_check=lambda: pytest.fail('the CPU model never asks for a GPU'))
    result = server.start(timeout=2)
    assert result['device'] == 'cpu' and result['owned']
    assert [c[0][0] for c in launched] == [found['executable'], cpu_build]
    command, env = launched[-1]
    assert command[command.index('-ngl') + 1] == '0' and command[command.index('-c') + 1] == '4096'
    assert command[command.index('--port') + 1] == '8096' and env['CUDA_VISIBLE_DEVICES'] == '-1'
    assert command[command.index('-m') + 1] == found['model']          # the same model, not another one
    server.close()


def test_cpu_server_refuses_when_memory_is_short(tmp_path, monkeypatch):
    monkeypatch.setattr(LocalSelector, 'health', lambda self: (_ for _ in ()).throw(ModelUnavailable('down')))
    monkeypatch.setattr('r10a.model.subprocess.Popen', lambda *a, **k: pytest.fail('no launch'))
    server = LocalModelServer(tmp_path / 'cpu', assets=assets(tmp_path), device='cpu', memory=lambda: 2**30)
    with pytest.raises(ModelUnavailable, match='メモリの空きが足りません'):
        server.start(timeout=1)


def test_waiting_for_the_gpu_says_recording_works_but_requests_still_see_it_unavailable():
    state = readiness({'status': 'unavailable', 'waiting_for_gpu': True, 'detail': 'グラボが見つかりません'},
                      {'status': 'ready'})
    assert state['title'] == '記録できます（ローカルLLMはグラボ待ち）' and state['mood'] == 'idle'
    assert 'ローカルLLM: グラボ待ち' in state['detail'] and '記録と意味検索は使えます' in state['detail']
    assert state['state'] == 'unavailable' and not state['ready']   # request paths still wait or stop
    failure = readiness({'status': 'unavailable', 'detail': 'broken'}, {'status': 'ready'})
    assert failure['mood'] == 'oops' and failure['title'] == '準備に問題があります'
    gone = readiness({'status': 'unavailable', 'waiting_for_gpu': True}, {'status': 'unavailable'})
    assert gone['mood'] == 'oops'   # without the embedder it is a real problem
    cpu = readiness({'status': 'ready', 'device': 'cpu'}, {'status': 'ready'})
    assert cpu['ready'] and 'ローカルLLM: 準備OK（CPU・遅め）' in cpu['detail']


def test_teruteru_does_not_cross_its_eyes_while_only_the_gpu_is_missing():
    adapter = make_adapter()
    adapter.update({'readiness': readiness({'status': 'unavailable', 'waiting_for_gpu': True,
                                            'detail': 'グラボが見つかりません'}, {'status': 'ready'})})
    mood, text = adapter.view.calls[-1][1:3]
    assert mood == 'idle' and '記録できます' in text and 'グラボが見つかりません' in text
    adapter.update({'readiness': readiness({'status': 'unavailable', 'detail': 'broken'}, {'status': 'ready'})})
    assert adapter.view.calls[-1][1] == 'oops'


class FakeServer:
    instances = []

    def __init__(self, directory, *, port=8097, context=8192, device='gpu', **kwargs):
        self.directory, self.port, self.device = Path(directory), port, device
        self.url = f'http://127.0.0.1:{port}'
        self.process, self.dead, self.fail = None, False, None
        FakeServer.instances.append(self)

    def start(self, timeout=None):
        if self.fail:
            raise self.fail
        self.process = object()
        return {'url': self.url, 'owned': True, 'device': self.device}

    def exited(self):
        return self.process is not None and self.dead

    def close(self):
        self.process = None


class FakeSelector:
    def __init__(self):
        self.url, self.up, self.calls = 'http://127.0.0.1:8097', True, []

    def health(self):
        if not (self.up() if callable(self.up) else self.up):
            raise ModelUnavailable('connection refused')
        return {'model_path': 'gemma-4-E4B-it-Q4_K_M.gguf'}

    def warmup(self):
        return {'source': 'fixture'}

    def propose_skill(self, *args):
        self.calls.append('propose_skill')
        return {}


@pytest.fixture
def unplugged(tmp_path, monkeypatch):
    FakeServer.instances = []
    gpu = {'ok': False}
    monkeypatch.setattr(controller_module, 'LocalModelServer', FakeServer)
    monkeypatch.setattr(controller_module, 'gpu_status',
                        lambda: (gpu['ok'], '' if gpu['ok'] else 'グラボが見つかりません（外れている可能性があります）'))
    c = Controller(tmp_path, native=False, driver=ReplayDriver([screen()]), selector=FakeSelector(), auto_model=False)
    c.auto_model = True   # manage the model as R10 does, with fakes in place of llama.cpp
    yield c, gpu
    c.close(); c.semantic.close(); c.store.close()


def gpu_ready(c):
    c.server = FakeServer(c.data_dir / 'model')
    c.server.start()
    c.model = {'status': 'ready', 'url': c.server.url, 'device': 'gpu'}


def test_an_unplugged_gpu_is_noticed_and_recording_state_is_untouched(unplugged):
    c, gpu = unplugged
    gpu_ready(c)
    c.recording, c.enabled = True, True
    c.selector.up = False
    c._watch_model_once(now=100)
    assert c.model['status'] == 'ready'           # one missed answer is not yet a loss
    c._watch_model_once(now=115)
    assert c.model['status'] == 'unavailable' and c.model['waiting_for_gpu']
    assert 'グラボが見つかりません' in c.model['detail'] and '記録はそのまま続けられます' in c.model['detail']
    assert c.server.process is None                # the owned GPU server was cleaned up
    assert c.recording and c.enabled               # recording does not depend on the GPU
    assert readiness(c.model, {'status': 'ready'})['mood'] == 'idle'


def test_a_crashed_owned_server_is_lost_at_once(unplugged):
    c, gpu = unplugged
    gpu_ready(c)
    c.server.dead = True
    c._watch_model_once(now=100)
    assert c.model['status'] == 'unavailable'


def test_failed_learning_inference_restarts_owned_gpu_despite_healthy_http(unplugged, monkeypatch):
    c, gpu = unplugged
    gpu_ready(c)
    c.semantic_state = {'status':'ready'}
    c.demonstrations.utterance('fixture','voice',Intent('narration','fixture',1.),
                               {'started_at':100,'ended_at':102,'timing_source':'audio_capture'})
    c.recording_session.update(state='deferred',deferral_kind='explanations',pending_explanations=1)
    c.last_activity = time.monotonic()-121
    c._idle_learning_signature = c._explanation_signature()
    server = c.server
    responding = False

    def warmup():
        if not responding:
            raise ModelUnavailable('inference unavailable')
        return {'source':'fixture'}

    monkeypatch.setattr(c.selector,'warmup',warmup)
    monkeypatch.setattr(c.retrospective,'run',lambda *a,**k: warmup() or {})
    assert c._organize_explanations(lambda:None)['state']=='deferred'
    assert c.selector.health()
    c._watch_model_once(now=100)
    c._watch_model_once(now=115)
    assert server.process is None and c.model['waiting_for_gpu']
    gpu['ok'] = responding = True
    c.selector.up = lambda: server.process is not None
    monkeypatch.setattr('r10a.model.discover_endpoints',lambda:[])
    c._watch_model_once(now=135)
    assert c.model['status']=='ready' and c.model['device']=='gpu'
    assert c.explanation_learning_due()
    assert c.recording_session['pending_explanations']==1
    monkeypatch.setattr(c.retrospective,'run',lambda *a,**k: {'groups':[{'state':'linked'}],'supported_links':0})
    monkeypatch.setattr(c,'_refresh_knowledge',lambda *a,**k: {'business':{}})
    c._learn_idle_explanations()
    assert c.recording_session['state']=='complete'
    assert c.recording_session['pending_explanations']==0


def test_warmup_failure_releases_owned_gpu_for_the_next_retry(unplugged, monkeypatch):
    c, gpu = unplugged
    gpu_ready(c)
    monkeypatch.setattr(c.selector,'warmup',lambda: (_ for _ in ()).throw(ModelUnavailable('lost inference')))
    c.probe_connections()
    assert c.model['waiting_for_gpu'] and c.server.process is None


def test_a_returned_gpu_takes_the_model_back_without_restarting_r10(unplugged, monkeypatch):
    c, gpu = unplugged
    c.model = {'status': 'unavailable', 'waiting_for_gpu': True, 'url': c.selector.url}
    probes = []
    monkeypatch.setattr(c, 'probe_connections', lambda: probes.append(True))
    c._watch_model_once(now=100)
    assert probes == []                            # still unplugged
    gpu['ok'] = True
    c._watch_model_once(now=110)
    assert probes == []                            # nvidia-smi is not run more than every 30 s
    c._watch_model_once(now=131)
    assert probes == [True]


def test_the_watch_leaves_a_running_request_alone(unplugged, monkeypatch):
    c, gpu = unplugged
    gpu_ready(c)
    c.selector.up, c.running = False, True
    for now in (100, 115, 130):
        c._watch_model_once(now=now)
    assert c.model['status'] == 'ready'


def test_a_request_without_a_gpu_starts_the_same_model_on_the_cpu_and_learning_still_waits(unplugged):
    c, gpu = unplugged
    c.model = {'status': 'unavailable', 'waiting_for_gpu': True, 'url': c.selector.url}
    c._model_for_request()
    cpu = c.cpu_server
    assert cpu.device == 'cpu' and cpu.port == 8096 and c.selector.url == cpu.url
    assert c.model['status'] == 'ready' and c.model['device'] == 'cpu' and 'CPU' in c.model['detail']
    assert not any(s.device == 'gpu' and s.process for s in FakeServer.instances)
    # Learning that can wait does not run on the CPU model.
    assert not c._learning_model_ready()
    waiting = c._learning_selector()
    assert hasattr(waiting, 'propose_skill') and waiting.url == cpu.url
    with pytest.raises(ModelUnavailable, match='グラボ待ち'):
        waiting.propose_skill({})
    assert c.selector.calls == []


def test_the_cpu_model_stops_when_idle_and_yields_to_a_returned_gpu(unplugged, monkeypatch):
    c, gpu = unplugged
    c.model = {'status': 'unavailable', 'waiting_for_gpu': True, 'url': c.selector.url}
    c._model_for_request()
    used = c._cpu_model_used_at
    c._next_gpu_check = used + 10**6               # look only at idleness here
    c._watch_model_once(now=used + 599)
    assert c.model['device'] == 'cpu'
    c._watch_model_once(now=used + 600)
    assert c.model['status'] == 'unavailable' and c.model['waiting_for_gpu'] and c.cpu_server is None
    c._model_for_request()
    probes = []
    monkeypatch.setattr(c, 'probe_connections', lambda: probes.append(True))
    gpu['ok'], c._next_gpu_check = True, 0.
    c._watch_model_once(now=c._cpu_model_used_at + 5)
    assert c.cpu_server is None and probes == [True] and 'グラボが戻りました' in c.model['detail']


def test_a_request_prefers_a_present_gpu_and_reports_a_failed_cpu_start(unplugged, monkeypatch):
    c, gpu = unplugged
    c.model = {'status': 'unavailable', 'waiting_for_gpu': True, 'url': c.selector.url}
    started = []
    def gpu_probe():
        started.append('gpu')
        c.model = {'status': 'ready', 'url': c.selector.url, 'device': 'gpu'}
    monkeypatch.setattr(c, '_probe_connections', gpu_probe)
    gpu['ok'] = True
    c._model_for_request()
    assert started == ['gpu'] and c.cpu_server is None and c.model['device'] == 'gpu'
    gpu['ok'] = False
    c.model = {'status': 'unavailable', 'waiting_for_gpu': True, 'url': c.selector.url}
    original = FakeServer.start
    monkeypatch.setattr(FakeServer, 'start', lambda self, timeout=None: (_ for _ in ()).throw(
        ModelUnavailable('メモリの空きが足りません（空き2.0GB・必要7.5GB）')))
    c._model_for_request()
    assert c.model['status'] == 'unavailable' and 'メモリの空きが足りません' in c.model['detail']
    assert c.cpu_server is None
    monkeypatch.setattr(FakeServer, 'start', original)
    c.preferences['cpu_model_fallback'] = False
    c._model_for_request()
    assert c.cpu_server is None and c.model['status'] == 'unavailable'


def test_probe_failure_for_lack_of_a_gpu_is_marked_as_waiting(unplugged, monkeypatch):
    c, gpu = unplugged
    c.selector.up = False
    monkeypatch.setattr('r10a.model.discover_endpoints', lambda: [])
    original = FakeServer.start
    def no_gpu(self, timeout=None):
        raise GPUUnavailable('グラボが見つかりません（外れている可能性があります）')
    monkeypatch.setattr(FakeServer, 'start', no_gpu)
    c.probe_connections()
    assert c.model['status'] == 'unavailable' and c.model['waiting_for_gpu']
    monkeypatch.setattr(FakeServer, 'start', original)
    # The model answers once R10's own server runs again on the returned GPU.
    c.selector.up = lambda: any(s.process for s in FakeServer.instances if s.url == c.selector.url)
    c.probe_connections()
    assert c.model['status'] == 'ready' and c.model['device'] == 'gpu'


@pytest.mark.parametrize('lines,expected', [
    ('',{}),
    ('load_tensors: offloading 5 repeating layers to GPU',{}),
    ('llm_load_tensors: offloaded 0/5 layers to GPU',dict(gpu_layers=0,total_layers=5,cuda_model_buffer=False)),
    ('load_tensors: offloaded 6/5 layers to GPU',{}),
    ('load_tensors: offloaded 2/5 layers to GPU\nload_tensors: offloaded 5/5 layers to GPU',{}),
    ('load_tensors: offloaded 2/5 layers to GPU\nload_tensors: CUDA_Host model buffer size = 5.00 MiB',
     dict(gpu_layers=2,total_layers=5,cuda_model_buffer=False)),
    ('0.00.123 I load_tensors: offloaded 5/5 layers to GPU\nload_tensors:  CUDA0 model buffer size =  5.25 MiB',
     dict(gpu_layers=5,total_layers=5,cuda_model_buffer=True)),
])
def test_model_only_records_layer_and_buffer_markers_from_this_launch(tmp_path,monkeypatch,lines,expected):
    from r10a.runtime_evidence import offload_text, start_measured
    found = assets(tmp_path)
    directory = tmp_path/'gpu'
    directory.mkdir()
    log = directory/'llama-server.log'
    log.write_bytes(b'load_tensors: offloaded 9/9 layers to GPU\nload_tensors: CUDA0 model buffer size = 99 MiB\n')
    def popen(command,stdout,**kwargs):
        stdout.write((lines+'\nPRIVATE_STRING\n').encode())
        stdout.flush()
        return FakeProcess()
    def health(self):
        if not server.process:
            raise ModelUnavailable('no server')
        return {'model_path':found['model']}
    monkeypatch.setattr('r10a.model.subprocess.Popen',popen)
    monkeypatch.setattr(LocalSelector,'health',health)
    server = LocalModelServer(directory,assets=found,gpu_check=lambda:(True,''))
    start_measured(server,timeout=1)
    assert server.offload == expected
    assert 'PRIVATE' not in offload_text(server.offload)
    assert ('CUDAモデル領域あり' in offload_text(server.offload)) == expected.get('cuda_model_buffer', False)
    server.close()
    # An unrelated listener answering health on the same port is never owned.
    external = LocalModelServer(directory,assets=found,gpu_check=lambda:(True,''))
    monkeypatch.setattr(LocalSelector,'health',lambda self:{'model_path':found['model']})
    assert not start_measured(external,timeout=1)['owned']
    assert not getattr(external,'offload',{})
