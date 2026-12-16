"""Read only this llama.cpp launch's startup markers. No log text leaves this module."""
import os
from pathlib import Path
import re


def start_measured(server, **options):
    """Observe an owned launch without changing any model or device policy."""
    previous = getattr(server,'process',None)
    if not hasattr(server,'directory'):
        return server.start(**options)
    if previous is None:
        server.offload = {}
    path = server.directory / 'llama-server.log'
    try:
        prior = path.stat()
    except FileNotFoundError:
        prior = None
    except OSError:
        # Diagnostics must never prevent a launch.
        prior = False
    result = server.start(**options)
    if getattr(server,'process',None) is previous:
        return result
    server.offload = {}
    log = getattr(server,'_log',None)
    if not log or not result or not result.get('owned') or prior is False:
        return result
    try:
        if prior is None or os.path.samestat(os.fstat(log.fileno()),prior):
            server.offload = launch_offload(log, prior.st_size if prior else 0)
    except (OSError,ValueError):
        pass
    return result


def launch_offload(log, offset):
    """Layer announcement and allocated CUDA model buffer, NOT utilization.

    Read through an independent handle (never move the child's write cursor).
    Missing, rotated, oversized, conflicting or unfamiliar output is unknown.
    """
    try:
        with Path(log.name).open('rb') as current:
            if not os.path.samestat(os.fstat(log.fileno()), os.fstat(current.fileno())):
                return {}
            current.seek(offset)
            startup = current.read(1024 * 1024 + 1)
    except (OSError, ValueError):
        return {}
    if len(startup) > 1024 * 1024:
        return {}
    counts, cuda = set(), False
    for line in startup.splitlines():
        line = re.sub(rb'\x1b\[[0-9;]*m', b'', line).strip()
        marker = re.fullmatch(rb'(?:[0-9.:]+ +)?(?:I +)?(?:llm_)?load_tensors: +(.+)', line)
        if not marker:
            continue
        body = marker[1]
        layers = re.fullmatch(rb'offloaded (\d{1,4})/(\d{1,4}) layers to GPU', body)
        if layers:
            counts.add((int(layers[1]), int(layers[2])))
        buffer = re.fullmatch(rb'CUDA\d+ model buffer size += +([0-9]{1,9}(?:\.\d{1,4})?) MiB', body)
        if buffer and float(buffer[1]) > 0:
            cuda = True
    if len(counts) != 1:
        return {}
    loaded, total = counts.pop()
    if not 0 <= loaded <= total or not total or (cuda and not loaded):
        return {}
    return {'gpu_layers': loaded, 'total_layers': total, 'cuda_model_buffer': cuda}


def offload_text(evidence):
    if not evidence:
        return 'GPUへの層の配置は未確認'
    count = f"{evidence['gpu_layers']}/{evidence['total_layers']}層"
    if not evidence['gpu_layers']:
        return f'GPUへの配置は{count}（モデル本体のGPU化なし）'
    buffer = 'CUDAモデル領域あり' if evidence['cuda_model_buffer'] else 'CUDAモデル領域は未確認'
    return f'llama.cppのGPU配置報告 {count}・{buffer}（使用率は未計測）'


def timing_lines(capacity):
    """Render nested measurements without summing them into elapsed time."""
    lines = []
    measured = (capacity or {}).get('measured',{})
    for phase, title in (('build','整理'),('verify','検証')):
        row = measured.get(phase,{})
        for key, label in (('ocr','画面の文字認識'),('embedding','埋め込み全体'),
                           ('speech_matching','音声と画面の照合全体'),
                           ('speech_embedding','  うち埋め込み（埋め込み全体にも含む）'),('slm','発話分類')):
            part = row.get(key,{})
            if part.get('calls') and 'seconds' in part:
                lines.append(f"  {title}・{label}: {part['seconds']:.1f}秒 / {part['calls']}回")
    return lines
