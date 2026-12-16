"""Standalone stdlib-only, content-free R10 diagnostics. Never imports R10.

Close R10 first. Recover stable DB/WAL copies locally, never the originals.
No images/audio, input strings, URLs, labels, IDs, filenames or raw errors are
exported. File headers are read for dimensions/duration; media is never decoded.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import shutil
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zipfile

PRIMITIVES = {'click_left','click_right','double_click','move','drag','scroll','key_chord',
              'key_down','key_up','mouse_down','mouse_up','type_text','wait'}
REASONS = {'before_frame_missing_or_stale','target_outside_capture','capture_failed',
           'input_processing_failed','hook_start_failed','hook_callback_failed',
           'input_helper_ended','input_hook_restart_failed',
           'boundary_result_image_missing','final_result_image_missing',
           'final_result_capture_failed','execution_recording_failed'}
EVENTS = {'recording_gap','recording_error','recording_boundary','recording_health',
          'recording_environment','observed','semantic_error','voice_original',
          'memory_teaching_started','memory_teaching_observed','memory_teaching_finished',
          'recording_session_result','model_readiness','action_result','clipboard','clipboard_error'}
AUXILIARY = {'move','wait','key_down','key_up','mouse_down','mouse_up'}
BEFORE_SOURCES = {'preinput','latest_frame'}
AFTER_SOURCES = {'settled','last_look','later_look','before_next_input','next_input_preframe','late_change','provided','finish'}
GAP_REASONS = {'next_input_too_soon','no_result_screen','finished_before_result'}
MOVE_KINDS = {'folded','kept_screen_changed','gesture','dropped'}
RELATIONS = {'during','announced','described'}
CLIP_FORMATS = {'text','private','image','files','empty','busy','error','unavailable','other'}
WITHHELD = {'credential_word','password_like','long_token','url_credentials','card_number','short_code'}
BUCKETS = {'memory.assets','passive.assets','voice','audio','embedding','knowledge-service'}
STATES = {'recording','waiting','organizing','complete','deferred','failed','interrupted',
          'empty','saved','stopped','linked','ready','unavailable','checking','off'}
REINSTALL_CAUSES = {'unknown','same_desktop','elevated_window','other_desktop'}
HOOK_MODES = {'process','thread'}


def exit_code_label(value):
    """How an input helper process ended: a number as Windows shows it, never text."""
    if type(value) is not int: return 'not_recorded'
    return hex(value & 0xFFFFFFFF) if value<0 or value>255 else str(value)


def hook_error_kind(value):
    """Which of R10's own fixed messages the input hook's error is; its text is not exported."""
    text=str(value)
    for label,start in (('helper_ended','入力フックの補助プロセスが終了'),('restart_failed','入力フックを再開できません'),
                        ('helper_reported','input helper:'),('start_timed_out','入力フックの開始がタイムアウト')):
        if text.startswith(start): return label
    return 'other'


def linked(path):
    info = path.lstat()  # distinguish missing paths from ordinary files on every platform
    return bool(info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT) if os.name=='nt' else stat.S_ISLNK(info.st_mode)


def directory_size(path, *, max_seconds=10, max_files=200000):
    """Metadata only; no filenames/content exported, no junction traversal."""
    result={'files':0,'bytes':0,'modified_today_bytes':0,'errors':0,'links_skipped':0,'truncated':False}
    deadline=time.monotonic()+max_seconds
    midnight=datetime.now().replace(hour=0,minute=0,second=0,microsecond=0).timestamp()
    if str(path).startswith(('\\\\','//')):return {'status':'network_path_skipped'}
    try:
        if linked(path):return {'status':'link_skipped'}
    except FileNotFoundError:return {'status':'missing'}
    except OSError:return {'status':'unavailable'}
    def failed(exc):result['errors']+=1
    for directory,dirs,names in os.walk(path,followlinks=False,onerror=failed):
        if time.monotonic()>deadline:result['truncated']=True;break
        keep=[]
        for name in dirs:
            try:
                if linked(Path(directory)/name):result['links_skipped']+=1
                else:keep.append(name)
            except OSError:result['errors']+=1
        dirs[:]=keep
        for name in names:
            if result['files']>=max_files or time.monotonic()>deadline:
                result['truncated']=True;break
            try:
                item=Path(directory)/name
                if linked(item):result['links_skipped']+=1;continue
                info=item.stat()
                result['files']+=1;result['bytes']+=info.st_size
                if info.st_mtime>=midnight:result['modified_today_bytes']+=info.st_size
            except OSError:result['errors']+=1
        if result['truncated']:break
    return {'status':'partial' if result['truncated'] or result['errors'] else 'ok',**result}


def windows_memory():
    if platform.system()!='Windows':return {'status':'unsupported'}
    # Fixed script. No user strings/paths are interpolated; no command lines,
    # usernames, model names or raw PowerShell errors enter the report.
    script=r'''
$ErrorActionPreference='Stop'
$pages=@(Get-CimInstance Win32_PageFileUsage)
$c=@($pages | Where-Object { $_.Name -like 'C:\*' })
$os=Get-CimInstance Win32_OperatingSystem
$system=Get-CimInstance Win32_ComputerSystem
$procs=@(Get-Process -Name python,pythonw,llama-server -ErrorAction SilentlyContinue)
[ordered]@{
 pagefile_allocated_mb=($pages | Measure-Object AllocatedBaseSize -Sum).Sum
 pagefile_used_mb=($pages | Measure-Object CurrentUsage -Sum).Sum
 pagefile_peak_used_mb=($pages | Measure-Object PeakUsage -Sum).Sum
 c_pagefile_allocated_mb=($c | Measure-Object AllocatedBaseSize -Sum).Sum
 c_pagefile_used_mb=($c | Measure-Object CurrentUsage -Sum).Sum
 physical_total_kb=$os.TotalVisibleMemorySize
 physical_free_kb=$os.FreePhysicalMemory
 virtual_total_kb=$os.TotalVirtualMemorySize
 virtual_free_kb=$os.FreeVirtualMemory
 automatic_pagefile=[bool]$system.AutomaticManagedPagefile
 python_llama_processes=$procs.Count
 python_llama_working_set_bytes=($procs | Measure-Object WorkingSet64 -Sum).Sum
 python_llama_private_bytes=($procs | Measure-Object PrivateMemorySize64 -Sum).Sum
} | ConvertTo-Json -Compress
'''
    try:
        raw=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],
            capture_output=True,text=True,timeout=35,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if raw.returncode:return {'status':'unavailable'}
        values=json.loads(raw.stdout)
        fields=('pagefile_allocated_mb','pagefile_used_mb','pagefile_peak_used_mb',
                'c_pagefile_allocated_mb','c_pagefile_used_mb','physical_total_kb','physical_free_kb',
                'virtual_total_kb','virtual_free_kb','python_llama_processes',
                'python_llama_working_set_bytes','python_llama_private_bytes')
        result={'status':'ok',**{k:number(values.get(k)) for k in fields}}
        if type(values.get('automatic_pagefile')) is bool:result['automatic_pagefile']=values['automatic_pagefile']
        return result
    except (OSError,ValueError,TypeError,AttributeError,subprocess.TimeoutExpired):return {'status':'unavailable'}


def audit_external_storage(root, progress=lambda label:None):
    home=Path.home(); local=Path(os.environ.get('LOCALAPPDATA',home/'AppData/Local'))
    temp=Path(tempfile.gettempdir()); windows=Path(os.environ.get('SystemRoot','C:/Windows'))
    directories={
        'application_folder_including_data':root.parent,
        'user_temp_all':temp,
        'astra_tray_cache':local/'r10-astra',
        'legacy_r10_config_cache':local/'r10',
        'pip_cache':Path(os.environ.get('PIP_CACHE_DIR',local/'pip/Cache')),
        'nvidia_dx_cache':local/'NVIDIA/DXCache',
        'nvidia_compute_cache':Path(os.environ.get('CUDA_CACHE_PATH',local/'NVIDIA/ComputeCache')),
        'directx_shader_cache':local/'D3DSCache',
        'user_crash_dumps':local/'CrashDumps',
        'windows_error_reports':Path(os.environ.get('ProgramData','C:/ProgramData'))/'Microsoft/Windows/WER',
        'windows_temp':windows/'Temp',
        'huggingface_cache':Path(os.environ.get('HF_HOME',home/'.cache/huggingface')),
        'lm_studio_models':home/'.cache/lm-studio/models',
        'lm_studio_models_alternate':home/'.lmstudio/models',
        'existing_tools_models':Path('C:/tools/models'),
    }
    # Conda usually stores pkgs next to envs, outside this app. Measure known
    # locations only; an active env itself is NOT a disposable download cache.
    directories['user_conda_packages']=home/'.conda/pkgs'
    prefix=Path(os.environ.get('CONDA_PREFIX',sys.prefix))
    directories['python_environment']=prefix
    directories['conda_base_packages']=(prefix.parent.parent if prefix.parent.name=='envs' else prefix)/'pkgs'
    result={'categories':{},'system_memory':windows_memory(),
            'scope':'Known locations only; overlapping categories must not be summed. Logical file sizes, not allocated disk space.',
            'attribution':'Current size and modification time do not establish which application created or grew a file.'}
    try:result['c_drive_free_bytes']=shutil.disk_usage('C:/').free if os.name=='nt' else None
    except OSError:result['c_drive_free_bytes']=None
    for label,path in directories.items():
        progress(label);result['categories'][label]={**directory_size(path),'on_c_drive':path.drive.casefold()=='c:'}
    result['system_files']={}
    for label,path in {'pagefile':Path('C:/pagefile.sys'),'swapfile':Path('C:/swapfile.sys'),
                       'hibernation':Path('C:/hiberfil.sys'),'kernel_crash_dump':windows/'MEMORY.DMP'}.items():
        try:
            if linked(path):result['system_files'][label]={'status':'link_skipped'}
            else:result['system_files'][label]={'status':'ok','bytes':path.stat().st_size}
        except FileNotFoundError:result['system_files'][label]={'status':'missing'}
        except OSError:result['system_files'][label]={'status':'unavailable'}
    # Identify our orphan temp snapshots as a subset, never include their names.
    totals=Counter({'directories':0,'files':0,'bytes':0,'errors':0,'links_skipped':0});partial=False
    try:
        for path in temp.iterdir():
            if path.name.startswith('r10-private-diagnostic-'):
                value=directory_size(path)
                totals['directories']+=1
                for key in ('files','bytes','errors','links_skipped'):totals[key]+=value.get(key,0)
                partial=partial or value['status']!='ok'
        result['categories']['r10_diagnostic_temp_subset']={'status':'partial' if partial else 'ok',**totals}
    except OSError:result['categories']['r10_diagnostic_temp_subset']={'status':'unavailable'}
    return result


def storage_delta(current,previous):
    result={'category_bytes_change':{}}
    for label,value in current.get('categories',{}).items():
        older=previous.get('categories',{}).get(label,{})
        if value.get('status')=='ok' and older.get('status')=='ok' and number(older.get('bytes')) is not None:
            result['category_bytes_change'][label]=value['bytes']-older['bytes']
    for key in ('c_drive_free_bytes',):
        if number(current.get(key)) is not None and number(previous.get(key)) is not None:
            result[key+'_change']=current[key]-previous[key]
    for key in ('c_pagefile_allocated_mb','pagefile_allocated_mb'):
        a=current.get('system_memory',{}).get(key);b=previous.get('system_memory',{}).get(key)
        if number(a) is not None and number(b) is not None:result[key+'_change']=a-b
    return result


def safe(value, allowed):
    return value if isinstance(value, str) and value in allowed else 'other'


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def summary(values):
    values = sorted(v for v in values if number(v) is not None)
    if not values: return {'count': 0}
    return {'count': len(values), 'min': round(values[0], 4), 'median': round(values[len(values)//2], 4),
            'p95': round(values[min(len(values)-1, int(len(values)*.95))], 4),
            'max': round(values[-1], 4), 'sum': round(sum(values), 4)}


def stamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return parsed.timestamp() if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc).timestamp()
    except (ValueError, TypeError, AttributeError, OverflowError): return None


def error_bucket(value):
    # Classification only. Never include captured raw text even when it looks harmless.
    text = str(value).lower()
    for label, patterns in (
        ('disk_full', ('disk is full','no space left','winerror 112','ディスクに十分')),
        ('permission', ('permission denied','access is denied','winerror 5','アクセスが拒否')),
        ('database_locked', ('database is locked','database table is locked')),
        ('database_constraint', ('constraint failed','constraint violation')),
        ('file_missing', ('no such file','cannot find','winerror 2','見つかりません')),
        ('capture_api', ('screen grab','bitblt','getdibits','mss','capture')),
        ('image_encoding', ('tile cannot extend','cannot write mode','encoder error','broken data stream')),
        ('timeout', ('timed out','timeout','タイムアウト')),
        ('memory', ('out of memory','memoryerror','メモリ'))):
        if any(p in text for p in patterns): return label
    return 'other_error'


@contextmanager
def readonly(path):
    wal = path.with_name(path.name+'-wal')
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError('R10をてるてるのメニューから終了してから診断してください。未反映のWALがあるため読み取りを中止しました。')
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        db.execute('PRAGMA query_only=ON'); yield db
    finally: db.close()


class SnapshotError(ValueError):
    """Fixed classification only; never carries source paths or database text."""


def fingerprint(path):
    if not path.exists(): return None
    if path.is_symlink(): raise SnapshotError('source_symlink')
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''): digest.update(block)
    stat=path.stat()
    return stat.st_size,stat.st_mtime_ns,digest.digest()


def wal_commits(path):
    """Validate the WAL prefix SQLite can recover, including rolling checksums.

    Reused WALs may contain an old tail. A torn final frame is also legal after
    a crash. Only the last committed, checksum-valid prefix is counted.
    """
    size=path.stat().st_size if path.exists() else 0
    if not size: return {'bytes':size,'committed_frames':0,'valid_frames':0}
    with path.open('rb') as stream:
        header=stream.read(32)
        if len(header)!=32: raise SnapshotError('invalid_wal_header')
        magic,version,page_size=struct.unpack('>III',header[:12])
        if magic not in (0x377f0682,0x377f0683) or version!=3007000 or not (512<=page_size<=65536) or page_size&(page_size-1):
            raise SnapshotError('invalid_wal_header')
        endian='<' if magic==0x377f0682 else '>'
        def checksum(block, state):
            a,b=state
            for x,y in struct.iter_unpack(endian+'II',block):
                a=(a+x+b)&0xffffffff; b=(b+y+a)&0xffffffff
            return a,b
        state=checksum(header[:24],(0,0))
        if state!=struct.unpack('>II',header[24:]): raise SnapshotError('invalid_wal_header')
        valid=committed=0
        while True:
            frame=stream.read(24+page_size)
            if len(frame)!=24+page_size: break
            if frame[8:16]!=header[16:24]: break
            candidate=checksum(frame[:8]+frame[24:],state)
            if candidate!=struct.unpack('>II',frame[16:24]): break
            if struct.unpack('>I',frame[:4])[0]==0: break
            state=candidate; valid+=1
            if struct.unpack('>I',frame[4:8])[0]: committed=valid
    return {'bytes':size,'committed_frames':committed,'valid_frames':valid,
            'ignored_tail_bytes':size-32-valid*(24+page_size)}


@contextmanager
def database_snapshot(source):
    # Never give SQLite a source filename: even mode=ro may create/update SHM.
    # Byte-copy only; recovery/checkpoint/backup operate inside this temp folder.
    paths=[source,source.with_name(source.name+'-wal'),source.with_name(source.name+'-shm'),
           source.with_name(source.name+'-journal')]
    before=[fingerprint(path) for path in paths]
    if before[3] and before[3][0]: raise SnapshotError('rollback_journal_present')
    with tempfile.TemporaryDirectory(prefix='r10-private-diagnostic-') as folder:
        copied=Path(folder)/'copy.sqlite3'
        shutil.copyfile(source,copied)
        if before[1] is not None: shutil.copyfile(paths[1],Path(str(copied)+'-wal'))
        if before!=[fingerprint(path) for path in paths]: raise SnapshotError('source_changed_during_copy')
        # Verify copied bytes too, not just stable source metadata.
        for original,target in ((before[0],copied),(before[1],Path(str(copied)+'-wal'))):
            actual=fingerprint(target)
            if (original is None)!=(actual is None) or (original and (original[0],original[2])!=(actual[0],actual[2])):
                raise SnapshotError('source_changed_during_copy')
        wal=wal_commits(Path(str(copied)+'-wal'))
        clean=Path(folder)/'snapshot.sqlite3'
        db=sqlite3.connect(copied,timeout=5)
        try:
            busy,logged,checkpointed=db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchone()
            expected=wal['committed_frames']
            if busy or (expected and logged!=expected) or (not expected and logged not in (-1,0)):
                raise SnapshotError('wal_recovery_mismatch')
            if db.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:
                raise SnapshotError('database_integrity_failed')
            output=sqlite3.connect(clean)
            try: db.backup(output)
            finally: output.close()
        finally: db.close()
        receipt={'status':'ok','source_unchanged_during_copy':True,'wal':wal,
                 'recovery_on_copy_only':True}
        yield clean,receipt


def decode(value):
    try:
        result = json.loads(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, TypeError): return {}


def inventory(root):
    groups = defaultdict(lambda: {'files': 0, 'bytes': 0})
    pngs = defaultdict(list); audio = []; failures = Counter(); files = {}
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(directory)/d).is_symlink()]
        for name in names:
            path = Path(directory)/name
            if path.is_symlink(): failures['symlink_skipped'] += 1; continue
            try:
                relative = path.relative_to(root)
                size = path.stat().st_size; files[str(path.resolve())] = size
                bucket = relative.parts[0] if relative.parts[0] in BUCKETS else ('database' if len(relative.parts)==1 and '.sqlite3' in name else 'other')
                suffix = path.suffix.lower()
                ext = suffix if suffix in {'.png','.jpg','.jpeg','.wav','.sqlite3','.json','.log','.gguf'} else 'other'
                group = groups[bucket+' / '+ext]; group['files'] += 1; group['bytes'] += size
                if suffix == '.png':
                    with path.open('rb') as stream: header = stream.read(24)
                    if header[:8] == b'\x89PNG\r\n\x1a\n' and len(header)==24:
                        w, h = struct.unpack('>II', header[16:24])
                        # Exact dimensions are numeric metadata, never image pixels.
                        pngs[str(w)+'x'+str(h)].append(size)
                    else: failures['invalid_png_header'] += 1
                elif suffix == '.wav':
                    try:
                        with wave.open(str(path), 'rb') as wav:
                            audio.append(wav.getnframes()/max(1, wav.getframerate()))
                    except (wave.Error, EOFError): failures['unreadable_wav_header'] += 1
            except OSError: failures['unreadable_file'] += 1
    return {'total_files': len(files), 'total_bytes': sum(files.values()),
            'by_category': dict(sorted(groups.items())),
            'png_dimensions': {k: summary(v) for k, v in sorted(pngs.items())},
            'wav_seconds': summary(audio), 'inventory_warnings': dict(failures)}, files


def resolve_asset(value, root, files):
    if not isinstance(value, str) or not value: return None
    # Paths are examined locally, never exported or followed outside the data root.
    candidate = Path(value)
    if candidate.is_absolute() and candidate.is_relative_to(root) and str(candidate) in files:
        return str(candidate)
    name = PureWindowsPath(value).name
    for folder in ('memory.assets','passive.assets'):
        candidate = root/folder/name
        if str(candidate) in files: return str(candidate)
    return None


def speech_summary(root,events,operations_at,database):
    """Counts and time gaps only: segments saved, transcribed, waiting; bound to
    operations by time; how far the nearest operation was (to tune the window)."""
    saved=[];relations=Counter();gaps=[];bound=set()
    for row in events:
        p=decode(row['payload'])
        if row['kind']=='voice_original':
            timing=p.get('timing') if isinstance(p.get('timing'),dict) else {}
            if number(timing.get('started_at')) is not None:
                saved.append((timing.get('segment_id'),timing['started_at'],
                              number(timing.get('speech_ended_at')) or number(timing.get('ended_at')) or timing['started_at']))
        elif row['kind']=='speech_binding':
            relations[safe(p.get('relation'),RELATIONS)]+=1
            if number(p.get('gap_seconds')) is not None:gaps.append(p['gap_seconds'])
            if isinstance(p.get('segment_id'),str):bound.add(p['segment_id'])
    transcribed=set()
    with readonly(database) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='utterances'").fetchone():
            for (data,) in db.execute('SELECT data FROM utterances'):
                u=decode(data)
                if isinstance(u.get('segment_id'),str):transcribed.add(u['segment_id'])
    pending=0
    try:
        value=json.loads((root/'voice'/'pending.json').read_text(encoding='utf-8'))
        pending=len(value) if isinstance(value,list) else 0
    except (OSError,ValueError):pass
    ids={s for s,_,_ in saved if isinstance(s,str)}
    before,after=[],[]
    starts=sorted(operations_at.values())
    for _,start,end in saved:
        earlier=[e for s,e in starts if e<start]
        later=[s for s,e in starts if s>end]
        # Same-clock comparison only when the operation is near (a different boot is hours away).
        if earlier and start-earlier[-1]<600:before.append(start-earlier[-1])
        if later and later[0]-end<600:after.append(later[0]-end)
    return {'segments_saved':len(saved),'segments_with_id':len(ids),'transcribed':len(ids&transcribed),
            'waiting_for_transcription':pending,'bound_to_operations':len(ids&bound),
            'binding_relations':dict(relations),'binding_gap_seconds':summary(gaps),
            'nearest_operation_before_speech_seconds':summary(before),
            'nearest_operation_after_speech_seconds':summary(after)}


def clipboard_summary(events):
    """Counts only. A copied text is never read here beyond whether it is empty:
    'withheld' are notes R10 screened as credential-like (kind and length kept),
    'unscreened_text' are text notes stored before that screening existed."""
    formats=Counter(); withheld=Counter(); kept=unscreened=0
    for row in events:
        if row['kind']!='clipboard':continue
        p=decode(row['payload']); kind=safe(p.get('format'),CLIP_FORMATS); formats[kind]+=1
        if kind!='text':continue
        if p.get('withheld'):withheld[safe(p.get('withheld'),WITHHELD)]+=1
        elif p.get('screen') is None and p.get('text'):unscreened+=1
        else:kept+=1
    return {'by_format':dict(formats),'text_withheld_by_reason':dict(withheld),
            'text_kept_after_screening':kept,'unscreened_text':unscreened}


def scope_summary(events):
    kinds = Counter(); reasons = Counter(); failed_actions = Counter(); errors = Counter(); ages = defaultdict(list)
    missing_ids = set(); boundary_ids = set(); timeline = defaultdict(Counter); codes=Counter()
    helper_endings = 0; helper_exits = Counter()
    first = next((stamp(row['created_at']) for row in events if stamp(row['created_at']) is not None), None)
    for row in events:
        kind = safe(row['kind'], EVENTS); kinds[kind] += 1
        p = decode(row['payload']); reason = safe(p.get('reason'), REASONS)
        at = stamp(row['created_at'])
        if kind in ('recording_gap','recording_error'):
            reasons[kind+' / '+reason] += 1
            if first is not None and at is not None: timeline[int(max(0,at-first)//300)]['diagnostic_events'] += 1
            if p.get('error') is not None:
                errors[error_bucket(p['error'])] += 1
                for family,code in re.findall(r'(?i)\b(winerror|errno)\s+(\d{1,5})\b',str(p['error'])):
                    codes[family.lower()+'_'+str(int(code))]+=1
            if reason=='input_helper_ended':
                # Each event stands for one or more endings seen in one look; the code is of the last.
                count=p.get('count') if type(p.get('count')) is int and 0<p['count']<100000 else 1
                helper_endings+=count; helper_exits[exit_code_label(p.get('exit_code'))]+=1
            if reason in ('before_frame_missing_or_stale','target_outside_capture'):
                primitive = safe(p.get('primitive'), PRIMITIVES); failed_actions[primitive] += 1
                a,b=number(p.get('at')),number(p.get('last_frame_at'))
                if a is not None and b is not None: ages[primitive].append(a-b)
            for identity in p.get('observation_ids',[]) if isinstance(p.get('observation_ids',[]),list) else []:
                if isinstance(identity,str):
                    missing_ids.add(identity)
                    if reason=='boundary_result_image_missing': boundary_ids.add(identity)
        if kind=='observed' and first is not None and at is not None: timeline[int(max(0,at-first)//300)]['saved_observation_events'] += 1
    return {'event_counts': dict(kinds), 'diagnostic_reasons': dict(reasons),
            'known_dropped_gestures_by_primitive': dict(failed_actions),
            'stale_preframe_age_seconds_by_primitive': {k: summary(v) for k,v in ages.items()},
            'unique_result_gap_observation_ids': len(missing_ids),
            'unique_boundary_result_gap_observation_ids': len(boundary_ids),
            'error_categories': dict(errors),'numeric_os_error_codes':dict(codes),
            'input_helper_endings':helper_endings,'input_helper_exit_codes':dict(helper_exits),
            'five_minute_buckets_from_first_event': {str(k):dict(v) for k,v in sorted(timeline.items())}}


def session_summary(session):
    result = {'state': safe(session.get('state'), STATES)}
    for key in ('recording_errors','target_observations','pending_index_observations','pending_explanations',
                'pending_knowledge_observations','missing_result_images','execution_observations',
                'input_down_seconds'):
        if number(session.get(key)) is not None: result[key] = session[key]
    result['saved_observation_ids_count'] = len(session.get('observation_ids',[])) if isinstance(session.get('observation_ids'),list) else 0
    start,end = stamp(session.get('started_at')),stamp(session.get('ended_at'))
    if start is not None and end is not None: result['duration_seconds'] = max(0,end-start)
    report = session.get('report')
    timings = report.get('timings') if isinstance(report,dict) else None
    if isinstance(timings,dict):
        allowed = ('lock_wait','explanations','source_intake','consolidation','compile_and_index',
                   'retention','image_audit','organization_total')
        measured = {key:round(timings[key],3) for key in allowed
                    if number(timings.get(key)) is not None and timings[key]>=0}
        if measured:result['organization_seconds']=measured
    checkpoint=session.get('organization_checkpoint')
    if isinstance(checkpoint,dict):
        stages={'waiting','explanations','source','consolidation','index','retention','image_audit'}
        stage=safe(checkpoint.get('stage'),stages)
        seconds=checkpoint.get('seconds')
        if isinstance(seconds,dict):
            measured={key:round(value,3) for key,value in seconds.items()
                      if key in stages and number(value) is not None and value>=0}
            result['organization_checkpoint']={'last_stage':stage,'measured_seconds':measured}
    return result


def audit_memory(root, files, task=None, database_path=None):
    path = database_path or root/'memory.sqlite3'
    if not path.is_file(): return {'status': 'missing'}
    session = decode((root/'recording-session.json').read_text(encoding='utf-8-sig')) if (root/'recording-session.json').is_file() else {}
    used = defaultdict(set); observed = {}; primitives = defaultdict(Counter); deleted=0; malformed=0
    methods=Counter()
    elapsed = defaultdict(list); events=[]; teaching=[]; selected=set()
    with readonly(path) as db:
        check = db.execute('PRAGMA quick_check').fetchall()
        integrity = len(check)==1 and check[0][0]=='ok'
        table_counts={t: db.execute('SELECT COUNT(*) FROM '+t).fetchone()[0] for t in ('nodes','edges','observations','events')}
        session_ids=set(session.get('observation_ids',[])) if isinstance(session.get('observation_ids'),list) else set()
        quality=Counter(); before_from=Counter(); after_from=Counter(); ages=[]; operations_at={}
        for row in db.execute('SELECT id,data,deleted_at FROM observations'):
            obs=decode(row['data']); raw=obs.get('raw_event',{})
            if not obs: malformed+=1;continue
            if raw.get('primitive') not in AUXILIARY and number(raw.get('action_started_at')) is not None:
                operations_at[row['id']]=(raw['action_started_at'],number(raw.get('action_ended_at')) or raw['action_started_at'])
            if row['id'] in session_ids and raw.get('primitive') not in AUXILIARY:
                # The latest recording, by the recorder's own account of each operation.
                quality['operations']+=1
                quality['before_present']+=bool(resolve_asset(obs.get('screenshot_path'),root,files))
                if any(k in raw.get('args',{}) for k in ('target','start')):
                    quality['target_expected']+=1
                    quality['target_present']+=bool(resolve_asset(obs.get('crop_path'),root,files))
                outs=[o for o in raw.get('outcomes',[]) if isinstance(o,dict)] if isinstance(raw.get('outcomes'),list) else []
                quality['after_present']+=any(resolve_asset(o.get('screenshot_path'),root,files) for o in outs)
                quality['with_approach']+=isinstance(raw.get('approach'),dict)
                before_from[safe(raw.get('before_source'),BEFORE_SOURCES) if raw.get('before_source') else 'unrecorded']+=1
                if outs:after_from[safe(outs[-1].get('source'),AFTER_SOURCES) if outs[-1].get('source') else 'unrecorded']+=1
                if number(raw.get('before_age')) is not None:ages.append(raw['before_age'])
            if row['deleted_at']: deleted+=1
            primitive=safe(raw.get('primitive'),PRIMITIVES); counts=primitives[primitive];counts['stored']+=1
            methods[safe(raw.get('input_method'),{'physical','external_injected'})]+=1
            for role,value in (('before',obs.get('screenshot_path')),('target',obs.get('crop_path'))):
                asset=resolve_asset(value,root,files)
                needed = role=='before' or any(k in raw.get('args',{}) for k in ('target','start'))
                if needed: counts[role+'_required']+=1;counts[role+('_present' if asset else '_missing')]+=1
                if asset: used[role].add(asset)
            outcomes=raw.get('outcomes',[]) if isinstance(raw.get('outcomes',[]),list) else []
            assets=[resolve_asset(o.get('screenshot_path'),root,files) for o in outcomes if isinstance(o,dict)]
            present=[p for p in assets if p]
            counts['after_present' if present else 'after_missing']+=1
            used['after'].update(present)
            a,b=number(raw.get('action_started_at')),number(raw.get('before_captured_at'))
            if a is not None and b is not None:elapsed[primitive].append(a-b)
            observed[row['id']]={'primitive':primitive,'before':bool(resolve_asset(obs.get('screenshot_path'),root,files)),
                                 'target':bool(resolve_asset(obs.get('crop_path'),root,files)), 'after':bool(present)}
        events=[dict(r) for r in db.execute('SELECT kind,payload,created_at FROM events ORDER BY created_at,id')]
    start,end=stamp(session.get('started_at')),stamp(session.get('ended_at'))
    in_session=[r for r in events if start is not None and stamp(r['created_at']) is not None
                and start<=stamp(r['created_at']) and (end is None or stamp(r['created_at'])<=end)]
    health=[]
    for row in events:
        p=decode(row['payload'])
        if row['kind']=='recording_health':
            item={k:p[k] for k in ('physical_inputs','accepted_inputs','external_inputs','dropped') if number(p.get(k)) is not None}
            pipeline=p.get('pipeline',{})
            if isinstance(pipeline,dict):
                item['pipeline']={k:pipeline[k] for k in ('queued_inputs','queue_high_water','processed_inputs',
                    'processing_lag_max_seconds','pinned_frame_bytes','pinned_frame_budget','pinned_frame_evictions',
                    'skipped_moves_under_load')
                    if number(pipeline.get(k)) is not None}
                for key,allowed in (('before_sources',BEFORE_SOURCES),('after_sources',AFTER_SOURCES),
                                    ('result_gaps',GAP_REASONS),('moves',MOVE_KINDS)):
                    if isinstance(pipeline.get(key),dict):
                        item['pipeline'][key]={k:v for k,v in pipeline[key].items() if k in allowed and number(v) is not None}
                item['pipeline'].update({k:pipeline[k] for k in ('look_ms_median','look_ms_p95','looks') if number(pipeline.get(k)) is not None})
            if number(p.get('process_cpu_percent')) is not None:item['process_cpu_percent']=p['process_cpu_percent']
            hook=p.get('hook',{})
            item['hook']={k:hook[k] for k in ('received','physical','injected','delivered','preinput_frames','preinput_lost',
                                              'hook_reinstalls','hook_reinstall_failures','restarts','restart_failures',
                                              'helper_endings','down_for','down_seconds') if number(hook.get(k)) is not None}
            item['hook'].update({k:hook[k] for k in ('ready','alive','receiving') if type(hook.get(k)) is bool})
            if hook.get('mode') is not None:item['hook']['mode']=safe(hook['mode'],HOOK_MODES)
            # Whether the in-process hook stood in for the helper; the reason is free text and stays here.
            item['hook']['fallback']=bool(hook.get('fallback_reason'))
            if isinstance(hook.get('helper_exit_codes'),list):
                item['hook']['helper_exit_codes']=[exit_code_label(v) for v in hook['helper_exit_codes'][-8:]]
            if isinstance(hook.get('hook_reinstall_causes'),dict):
                item['hook']['hook_reinstall_causes']={k:v for k,v in hook['hook_reinstall_causes'].items()
                                                       if k in REINSTALL_CAUSES and number(v) is not None}
            capture=hook.get('capture')
            if isinstance(capture,dict):
                item['hook']['capture']={k:capture[k] for k in ('captures','median_ms','p95_ms','max_ms','over_budget','budget_ms',
                    'pauses','skipped_while_paused','failed','hook_timeout_ms') if number(capture.get(k)) is not None}
                if type(capture.get('paused')) is bool:item['hook']['capture']['paused']=capture['paused']
            if hook.get('error'):
                item['hook']['error_category']=error_bucket(hook['error'])
                item['hook']['error_kind']=hook_error_kind(hook['error'])
            health.append(item)
        if row['kind']=='memory_teaching_finished':
            evidence=p.get('evidence',{});errors=p.get('errors',[])
            ids=[o for o in p.get('observation_ids',[]) if isinstance(o,str)]
            item={'state':safe(p.get('state'),STATES),
                  'declared_evidence':{k:evidence[k] for k in ('actions','moves','missing_before','missing_crop','missing_after') if number(evidence.get(k)) is not None},
                  'error_events':scope_summary([{'kind':e.get('kind'),'payload':json.dumps(e),'created_at':row['created_at']} for e in errors if isinstance(e,dict)]),
                  'observation_ids_count':len(ids),'current_assets':{}}
            for role in ('before','target','after'):
                item['current_assets'][role+'_missing']=sum(not observed[o][role] for o in ids if o in observed and observed[o]['primitive'] not in ('move','key_down','key_up','mouse_down','mouse_up','wait'))
            item['absent_observation_ids']=sum(o not in observed for o in ids)
            teaching.append(item)
            if task and task.casefold() in str(p.get('goal','')).casefold():selected.update(ids)
    speech=speech_summary(root,events,operations_at,path)
    referenced=set().union(*used.values()) if used else set()
    all_image_files={p for p in files if Path(p).suffix.lower() in ('.png','.jpg','.jpeg')}
    return {'status':'ok','quick_check_ok':integrity,'table_counts':table_counts,
            'deleted_observations':deleted,'malformed_observation_records':malformed,
            'stored_by_primitive':{k:dict(v) for k,v in primitives.items()},'stored_input_methods':dict(methods),
            'latest_session_stored_by_primitive':dict(Counter(observed[o]['primitive'] for o in session.get('observation_ids',[]) if o in observed)),
            'successful_preframe_age_seconds_by_primitive':{k:summary(v) for k,v in elapsed.items()},
            'image_reference_bytes_by_role_nonadditive':{k:sum(files[p] for p in paths) for k,paths in used.items()},
            'referenced_image_unique_files':len(referenced),'referenced_image_unique_bytes':sum(files[p] for p in referenced),
            'images_not_referenced_by_memory_only_files':len(all_image_files-referenced),
            'images_not_referenced_by_memory_only_bytes':sum(files[p] for p in all_image_files-referenced),
            'unreferenced_note':'Other databases or retained published knowledge may still reference these images. Do not delete based on this count.',
            'latest_recording_session':session_summary(session), 'latest_session_event_scope':scope_summary(in_session),
            'all_event_scope':scope_summary(events),'clipboard_notes':clipboard_summary(events),
            'latest_recording_quality':{**dict(quality),'before_sources':dict(before_from),'after_sources':dict(after_from),
                                        'before_age_seconds':summary(ages)},
            'speech':speech,
            'recording_health_snapshots':health[-10:],
            'recent_teachings':teaching[-10:],
            'selected_task':{'filter_applied':bool(task),'matched_teaching_observations':len(selected),
                             'note':'Local keyword matching is a diagnostic hint, never a deletion plan.'}}


def audit_semantic(root, database_path=None):
    path=database_path or root/'semantic.sqlite3'
    if not path.is_file():return {'status':'missing'}
    with readonly(path) as db:
        rows=[dict(r) for r in db.execute('SELECT dimension,COUNT(*) AS vectors,SUM(LENGTH(vector)) AS vector_bytes FROM semantic_vectors GROUP BY dimension')]
        representations=db.execute('SELECT COUNT(*) FROM semantic_representations').fetchone()[0]
        observation_ids=db.execute('SELECT COUNT(DISTINCT observation_id) FROM semantic_representations').fetchone()[0]
    return {'status':'ok','dimensions':rows,'representations':representations,'indexed_distinct_observations':observation_ids}


def audit_nightly(root, *, expected_head=None):
    """Only allowlisted scalars from the organization journal enter the share ZIP."""
    source=root/'knowledge.sqlite3'
    if not source.is_file():
        return {'status':'missing'}

    def measures(data,keys):
        return {k:v for k in keys if (v:=number(data.get(k))) is not None and v>=0}

    def offload_fields(progress):
        value = progress.get('speech_offload')
        if progress.get('speech_model')!='gpu' or not isinstance(value,dict):
            return {}
        loaded,total,cuda = (value.get(k) for k in ('gpu_layers','total_layers','cuda_model_buffer'))
        if (type(loaded) is not int or type(total) is not int or type(cuda) is not bool
                or not 0 <= loaded <= total <= 9999 or total==0 or (cuda and not loaded)):
            return {}
        return {'gpu_layers':loaded,'total_layers':total,'cuda_model_buffer':cuda}

    def capacity_fields(receipt):
        capacity = receipt.get('capacity')
        if not isinstance(capacity,dict):
            return {}
        estimate_keys = ('sample_count','remaining_budget_seconds','elapsed_at_forecast_seconds',
                         'fixed_remaining_seconds','budget_after_fixed_seconds','graph_seconds_per_observation',
                         'estimated_graph_seconds','graph_observation_capacity','estimated_remaining_seconds',
                         'estimated_total_seconds','estimated_headroom_seconds','estimated_over_budget_seconds',
                         'embedding_requests_pending')
        stages = ('setup','ocr','embedding','slm')
        estimate_keys += tuple(f'{stage}_{field}' for stage in stages if stage!='setup' for field in
                               ('seconds_per_request','estimated_requests','estimated_seconds','request_capacity'))
        stages += ('speech_matching','speech_embedding')
        measured = capacity.get('measured',{})
        forecasts = {}
        for name in ('forecast','verification_forecast'):
            if forecast:=capacity.get(name):
                forecasts[name] = {'state':safe(forecast.get('state'),{'collecting_samples',
                    'collecting_changed_history_samples','collecting_inference_samples','estimated','estimated_extrapolated'}),
                    **measures(forecast,estimate_keys)}
        return {'capacity':{
            'workload':measures(capacity.get('workload') or {},('graph_observations','changed_inputs','changed_images','explanation_groups')),
            **forecasts,
            'measured':{phase:{stage:measures(row[stage],('calls','seconds')) for stage in stages if stage in row}
                        for phase in ('build','verify') if (row:=measured.get(phase))}}}

    try:
        with database_snapshot(source) as (snapshot,_), readonly(snapshot) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nightly_runs'").fetchone():
                return {'status':'not_run'}
            active=db.execute('SELECT revision_id FROM knowledge_active WHERE singleton=1').fetchone()
            active=active[0] if active else None
            switch=db.execute('SELECT COALESCE(MAX(id),0) FROM knowledge_switches').fetchone()[0]
            page_size=db.execute('PRAGMA page_size').fetchone()[0]
            reusable_bytes=page_size*db.execute('PRAGMA freelist_count').fetchone()[0]
            runs=[]
            for raw, in db.execute('SELECT receipt FROM nightly_runs ORDER BY rowid DESC LIMIT 8'):
                row=json.loads(raw)
                proof=row.get('verification',{})
                published=row.get('publication')
                runs.append({'state':safe(row.get('state'),{'running','waiting','complete','prepared','expired','stale','interrupted'}),
                    'phase':safe(row.get('phase'),{'capture','build','verify','publish','done'}),
                    'reason':safe(row.get('reason'),{'time_budget','database_busy','embedding_unavailable',
                        'image_holdout_pending','phase_failed','cancelled','input_versions_or_head_changed',
                        'source_changed_during_capture','completed_publication_is_no_longer_current',
                        'explanations_model_unavailable','screen_reading_timed_out'}),
                    'speech_model':safe(row.get('progress',{}).get('speech_model'),
                                        {'gpu','external','cpu','unavailable'}),
                    'speech_offload':offload_fields(row.get('progress',{})),
                    'embedding_mode':('cpu_requested' if row.get('progress',{}).get('embedding_mode')=='cpu_requested'
                                      else 'unknown'),
                    'is_current_publication':bool(active and published==[active,switch] and
                                                  (expected_head is None or published==expected_head)),
                    **measures(row,('elapsed_seconds','active_work_seconds')),
                    **capacity_fields(row),
                    'phase_seconds':measures(row.get('phase_seconds',{}),('capture','build','verify','publish')),
                    'progress':measures(row.get('progress',{}),('captured','procedures','holdout_groundings','holdout_remaining',
                        'explanation_groups_pending','explanation_reused_groups','explanation_relinked_groups',
                        'explanation_reclassified_groups','collected_generations','screens_total','screens_read',
                        'screens_unreadable',
                        'indexed_screens','total_screens','embeddings_made')),
                    'coverage':measures(proof.get('coverage',{}),('observations','active_occurrences','active_edges',
                        'active_nodes','active_procedures','archived_routes','dormant_observations','dormant_auxiliary','excluded_observations')),
                    'work':measures(proof,('route_views','concept_views','route_embeddings_created','image_reads',
                        'procedures_described_by_screen','procedures_without_search_text',
                        'asset_cache_hits','affected_observations','changed_assets','jobs_to_check','ocr_calls','rebuilt_procedures',
                        'reused_sections','extracted_sections','reused_source_candidates','extracted_source_candidates'))})
        layers={}
        for key,base in (('knowledge','knowledge.sqlite3'),('nightly_index','nightly.semantic.sqlite3'),
                         ('image_fingerprints','nightly-assets.sqlite3'),('visual_cache','nightly-passive.sqlite3'),
                         ('retrospective','nightly-retrospective.sqlite3')):
            layers[key]=sum(p.stat().st_size for suffix in ('','-wal','-shm')
                           if (p:=root/(base+suffix)).is_file() and not linked(p))
    except (SnapshotError,OSError,sqlite3.Error,ValueError,KeyError,TypeError,AttributeError):
        return {'status':'unavailable'}
    return {'status':'ok','runs':runs,'derived_bytes':layers,'knowledge_reusable_bytes':reusable_bytes}


def diagnose(root, task=None):
    root=Path(root).resolve()
    if not root.is_dir(): raise ValueError('dataフォルダーが見つかりません。R10のdataを指定してください。')
    sizes,files=inventory(root)
    report={'schema':'r10-content-free-diagnostics-v4','generated_utc':datetime.now(timezone.utc).isoformat(),
            'privacy':{'raw_media_included':False,'raw_text_included':False,'paths_ids_urls_included':False,
                       'raw_error_messages_included':False,'source_read_only':True},
            'environment':{'python':platform.python_version(),'system':platform.system(),'release':platform.release(),
                           'cpu_count':os.cpu_count(),'disk_free_bytes':shutil.disk_usage(root).free},
            'storage':sizes}
    # Public application code fingerprints identify the deployed implementation,
    # without exposing paths or contents of company records.
    report['application_code_sha256']={}
    for name in ('observation','controller','awake_teaching','recording_report','native','voice'):
        path=root.parent/'src'/'r10a'/(name+'.py')
        if path.is_file() and not path.is_symlink():
            report['application_code_sha256'][name]=hashlib.sha256(path.read_bytes()).hexdigest()
    report['database_snapshots']={}
    report['nightly_organization']=audit_nightly(root)
    for name in ('memory','semantic'):
        path=root/(name+'.sqlite3')
        if not path.is_file():
            report[name]={'status':'missing'}
            continue
        try:
            with database_snapshot(path) as (snapshot,receipt):
                report[name]=audit_memory(root,files,task,snapshot) if name=='memory' else audit_semantic(root,snapshot)
                report['database_snapshots'][name]=receipt
        except SnapshotError as exc:
            report[name]={'status':'unavailable','reason':str(exc)}
            report['database_snapshots'][name]={'status':'unavailable','reason':str(exc)}
        except (sqlite3.Error,OSError,ValueError,TypeError,KeyError) as exc:
            report[name]={'status':'unavailable','exception_type':type(exc).__name__}
            report['database_snapshots'][name]={'status':'unavailable','exception_type':type(exc).__name__}
    report['interpretation_limits']=[
        'Diagnostic events are not the number of failed clicks. Inspect primitive breakdown.',
        'Dropped gestures with known primitives are a lower bound; completely unobserved input cannot be counted.',
        'The latest normal recording interval and later teachings are separate.',
        'Missing before/target=0 means no missing images, not zero captured images.',
        'Recording/semantic indexing is distinct from reusable procedure extraction and native replay success.',
        'Close R10 first. Stable byte copies do not prove that no application process is running.',
        'Snapshots are per database, not one atomic transaction across all databases and media.',
        'No source data was deleted, repaired, consolidated or sent over the network.']
    return report


def render(report):
    lines=['R10 送付用診断サマリー v4（記録の作り直し: 操作前後の画像・声の結び付き）',
           '元データは読み取り専用。削除・修復・モデル起動・ネットワーク送信はしていません。','',
           '画像・音声・入力文・URL・パス・生エラー文は含めません。']
    external=report.get('external_storage')
    if external:
        lines+=['','フォルダー外も含む容量（項目は重複するため合計しない）:']
        for name,value in external['categories'].items():
            lines.append('  '+name+': '+str(round(value.get('bytes',0)/1024**3,3))+' GiB / '+value['status'])
        lines+=['Windowsメモリー・ページファイル: '+json.dumps(external['system_memory'],ensure_ascii=False),
                'Windows管理ファイル（削除しない）: '+json.dumps(external.get('system_files',{}),ensure_ascii=False),
                '前回測定との差（初回は空）: '+json.dumps(report.get('external_storage_delta',{}),ensure_ascii=False),
                '更新日が今日のファイル容量は「今日増えた量」ではありません。原因帰属には前後の差を使います。']
    if report.get('storage_only'):
        lines+=['','容量のみの診断です。記録DBは開いていません。R10稼働中と終了後にそれぞれ実行できます。']
        return '\n'.join(lines)+'\n'
    lines+=['','記録dataの保存容量: '+str(round(report['storage']['total_bytes']/1024**3,3))+' GiB']
    for k,v in report['storage']['by_category'].items():lines.append(f"  {k}: {v['files']}ファイル / {v['bytes']/1024**2:.2f} MiB")
    lines+=['','WAV合計秒数: '+str(report['storage']['wav_seconds'].get('sum',0))]
    lines.append('夜間整理の工程時間・全履歴の被覆・派生容量: '+json.dumps(report.get('nightly_organization',{}),ensure_ascii=False))
    memory=report.get('memory',{})
    for name in ('memory','semantic'):
        status=report.get(name,{})
        receipt=report.get('database_snapshots',{}).get(name,{})
        lines.append(name+' DB診断: '+json.dumps({'status':status.get('status'),'reason':status.get('reason'),
                    'exception_type':status.get('exception_type'),'snapshot':receipt},ensure_ascii=False))
    if any(report.get(name,{}).get('status')=='unavailable' for name in ('memory','semantic')):
        lines.append('一部のDBを診断できませんでした。容量集計は保存済みです。WALを削除せず、この診断ZIPで状況を確認してください。')
    lines+=['','保存件数: '+json.dumps(memory.get('table_counts',{}),ensure_ascii=False),
            '通常記録の警告: '+json.dumps(memory.get('latest_recording_session',{}),ensure_ascii=False),
            '通常記録の原因別件数: '+json.dumps(memory.get('latest_session_event_scope',{}).get('diagnostic_reasons',{}),ensure_ascii=False),
            '通常記録の未保存操作（種類別）: '+json.dumps(memory.get('latest_session_event_scope',{}).get('known_dropped_gestures_by_primitive',{}),ensure_ascii=False),
            '入力の受け口が終了した回数と終了コード（直近の記録 / 全期間。起動し直し・入れ直しの回数は下の健康記録の hook）: '
            +json.dumps({name:{key:memory.get(scope,{}).get(key) for key in ('input_helper_endings','input_helper_exit_codes')}
                         for name,scope in (('latest','latest_session_event_scope'),('all','all_event_scope'))},ensure_ascii=False),
            '直近実演: '+json.dumps(memory.get('recent_teachings',[]),ensure_ascii=False),
            'コピーした内容の記録（件数だけ。withheld=パスワードらしいため中身を残さなかった、'
            'unscreened_text=その判定より前の版で文字のまま残っている）: '
            +json.dumps(memory.get('clipboard_notes',{}),ensure_ascii=False),
            '最新の記録の操作前・対象・操作後（件数・出どころ・操作前の画面の古さ）: '
            +json.dumps(memory.get('latest_recording_quality',{}),ensure_ascii=False),
            '声（保存・書き起こし・書き起こし待ち・時刻で操作に結び付いた区間、最寄りの操作までの秒数）: '
            +json.dumps(memory.get('speech',{}),ensure_ascii=False),
            '撮影と処理（直近の健康記録: 補助プロセスの撮影時間・R10のCPU・遅れ）: '
            +json.dumps((memory.get('recording_health_snapshots') or [{}])[-1],ensure_ascii=False),
            '詳しい集計は report.json。共有するのはこの診断ZIPだけです。元のDBやログは同梱しません。']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'diagnostic-reports')
    parser.add_argument('--task',help='Optional local-only teaching goal filter; the string is never exported')
    parser.add_argument('--storage-only',action='store_true',help='Metadata and Windows memory only; does not open recording databases')
    parser.add_argument('--skip-external-storage',action='store_true',help='Skip additional directory/Windows memory checks')
    args=parser.parse_args(argv)
    source=args.data.resolve();destination=args.output.resolve()
    if destination.is_relative_to(source):raise ValueError('診断の出力先はdataの外に指定してください。')
    if args.storage_only:
        report={'schema':'r10-content-free-diagnostics-v4','storage_only':True,
                'generated_utc':datetime.now(timezone.utc).isoformat(),
                'privacy':{'raw_media_included':False,'raw_text_included':False,'paths_ids_urls_included':False,
                           'raw_error_messages_included':False,'source_read_only':True}}
    else:report=diagnose(source,args.task)
    if not args.skip_external_storage:
        print('R10診断 v3: フォルダー外容量とページファイルを確認します。削除は行いません。',flush=True)
        external=audit_external_storage(source,lambda label:print('容量確認: '+label,flush=True))
        report['external_storage']=external
        baseline=destination/'storage-baseline.json'
        try:report['external_storage_delta']=storage_delta(external,json.loads(baseline.read_text(encoding='utf-8')))
        except (OSError,ValueError,TypeError,AttributeError,KeyError):report['external_storage_delta']={}
        destination.mkdir(parents=True,exist_ok=True)
        temporary=baseline.with_suffix('.tmp')
        temporary.write_text(json.dumps(external),encoding='utf-8');temporary.replace(baseline)
    destination=destination/datetime.now().strftime('%Y%m%d-%H%M%S-%f');destination.mkdir(parents=True)
    (destination/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (destination/'summary.txt').write_text(render(report),encoding='utf-8-sig')
    with zipfile.ZipFile(destination/'R10-diagnostics-share.zip','w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(destination/'report.json','report.json');archive.write(destination/'summary.txt','summary.txt')
    partial=any(report.get(name,{}).get('status')=='unavailable' for name in ('memory','semantic'))
    print('R10診断 v3（WAL・フォルダー外容量対応）: '+('一部診断未完了。容量集計と失敗分類を保存しました。' if partial else '診断完了。'))
    print('送付用は新しく生成された R10-diagnostics-share.zip だけです。')
    print(str(destination))


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    try:main()
    except (RuntimeError,ValueError) as exc:print(str(exc));raise SystemExit(1)
    except Exception as exc:
        print('診断を中止しました。例外の種類: '+type(exc).__name__+'（生のエラー文は出力しません）')
        raise SystemExit(1)
