"""Durable derived execution checkpoints. Never write to the recording DB."""
from copy import deepcopy
import json
import os
import sys
from uuid import uuid4

from .schema import utcnow

VERSION='business-checkpoint-v1'


def process_stamp(pid):
    """Read process creation identity; never signal or terminate a process."""
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(ctypes.c_ulonglong)]*4)]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return {'alive':ctypes.get_last_error()==5,'created':None}
        try:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):return {'alive':True,'created':None}
            if code.value!=259:return {'alive':False,'created':None}
            times=[ctypes.c_ulonglong() for _ in range(4)]
            ok=kernel.GetProcessTimes(handle,*(ctypes.byref(v) for v in times))
            return {'alive':True,'created':str(times[0].value) if ok else None}
        finally:kernel.CloseHandle(handle)
    try:
        os.kill(pid,0)  # POSIX existence check only; Windows never uses this.
        created=None
        try:created=open('/proc/%d/stat'%pid).read().split(') ',1)[1].split()[19]
        except OSError:pass
        return {'alive':True,'created':created}
    except ProcessLookupError:return {'alive':False,'created':None}
    except PermissionError:return {'alive':True,'created':None}


def owner_alive(owner):
    stamp=process_stamp(owner['pid'])
    return stamp['alive'] and (stamp['created'] is None or owner.get('created') is None or stamp['created']==owner['created'])


class ExecutionJournal:
    def __init__(self,memory):
        self.memory=memory
        with memory.lock:
            memory.db.execute('PRAGMA synchronous=FULL')
            memory.db.executescript('''
                CREATE TABLE IF NOT EXISTS business_checkpoints(id TEXT PRIMARY KEY,data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS business_checkpoint_events(
                    id INTEGER PRIMARY KEY,run_id TEXT NOT NULL,kind TEXT NOT NULL,data TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS business_checkpoint_by_run ON business_checkpoint_events(run_id,id);
                CREATE TABLE IF NOT EXISTS business_checkpoint_sequence(singleton INTEGER PRIMARY KEY,value INTEGER NOT NULL);
                INSERT OR IGNORE INTO business_checkpoint_sequence SELECT 1,COALESCE(max(id),0) FROM business_checkpoint_events;
            ''')
            memory.db.commit()

    def load(self,run_id):
        with self.memory.lock:
            row=self.memory.db.execute('SELECT data FROM business_checkpoints WHERE id=?',(run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def pending(self,goal=None,constraints=None):
        with self.memory.lock:
            rows=self.memory.db.execute('SELECT data FROM business_checkpoints ORDER BY rowid DESC').fetchall()
        result=[]
        for row, in rows:
            cp=json.loads(row)
            if cp['run'].get('state')=='completed':continue
            if goal is not None and cp['plan']['goal'].strip()!=goal.strip():continue
            if constraints is not None and cp['plan'].get('constraints','')!=constraints:continue
            result.append(cp)
        return result

    def feedback_sources(self, after=0, limit=16):
        """Changed durable runs, ordered by their last event (not their first)."""
        with self.memory.lock:
            rows=self.memory.db.execute('''SELECT c.data,e.sequence FROM business_checkpoints c
                JOIN (SELECT run_id,max(id) AS sequence FROM business_checkpoint_events
                      WHERE id>? GROUP BY run_id ORDER BY max(id) LIMIT ?) e ON e.run_id=c.id
                ORDER BY e.sequence''',(after,limit)).fetchall()
        return [(json.loads(raw),sequence) for raw,sequence in rows]

    def claim(self,run_id,new_checkpoint=None):
        memory=self.memory
        with memory.lock:
            memory.db.execute('BEGIN IMMEDIATE')
            try:
                row=memory.db.execute('SELECT data FROM business_checkpoints WHERE id=?',(run_id,)).fetchone()
                cp=json.loads(row[0]) if row else deepcopy(new_checkpoint)
                if not cp:raise ValueError('再開する実行記録がありません。')
                if cp.get('schema')!=VERSION:raise ValueError('未対応の実行記録です。')
                if cp.get('owner') and owner_alive(cp['owner']):raise ValueError('この仕事は別の実行処理が使用中です。')
                # The owner and duplicate-request checks share the write lock.
                # Two processes cannot both pass an earlier pending() query.
                for other_raw, in memory.db.execute('SELECT data FROM business_checkpoints WHERE id<>?',(run_id,)).fetchall():
                    other=json.loads(other_raw)
                    if other.get('owner') and owner_alive(other['owner']):
                        raise ValueError('別の実行処理がPCを操作中です。二重に入力を開始しません。')
                    if (not row and other['run']['state']!='completed' and other['plan']['goal'].strip()==cp['plan']['goal'].strip()
                            and other['plan'].get('constraints','')==cp['plan'].get('constraints','')):
                        raise ValueError('同じ依頼の未完了記録があります。保存済みの実行から再開してください。')
                stamp=process_stamp(os.getpid())
                cp['owner']={'pid':os.getpid(),'created':stamp['created'],'token':uuid4().hex}
                self._store(cp,'claimed',{})
                memory.db.commit();return cp
            except BaseException:memory.db.rollback();raise

    def _store(self,cp,kind,payload):
        cp['updated_at']=utcnow();memory=self.memory
        memory.db.execute('INSERT OR REPLACE INTO business_checkpoints VALUES(?,?)',
            (cp['id'],json.dumps(cp,ensure_ascii=False)))
        memory.db.execute('INSERT OR REPLACE INTO business_runs VALUES(?,?)',
            (cp['id'],json.dumps(cp['run'],ensure_ascii=False)))
        sequence=memory.db.execute('SELECT value FROM business_checkpoint_sequence WHERE singleton=1').fetchone()[0]+1
        memory.db.execute('UPDATE business_checkpoint_sequence SET value=? WHERE singleton=1',(sequence,))
        memory.db.execute('INSERT INTO business_checkpoint_events(id,run_id,kind,data,created_at) VALUES(?,?,?,?,?)',
            (sequence,cp['id'],kind,json.dumps(payload,ensure_ascii=False),cp['updated_at']))

    def save(self,cp,kind,payload=None):
        memory=self.memory
        with memory.lock,memory.db:
            stored=memory.db.execute('SELECT data FROM business_checkpoints WHERE id=?',(cp['id'],)).fetchone()
            if not stored:raise ValueError('実行記録がありません。入力を止めました。')
            owner=json.loads(stored[0]).get('owner')
            if not owner or not cp.get('owner') or owner['token']!=cp['owner']['token']:
                raise ValueError('実行記録の使用権が変わりました。入力を止めました。')
            self._store(cp,kind,payload or {})

    def release(self,cp):
        memory=self.memory
        with memory.lock,memory.db:
            row=memory.db.execute('SELECT data FROM business_checkpoints WHERE id=?',(cp['id'],)).fetchone()
            if not row:return
            stored=json.loads(row[0]);owner=stored.get('owner')
            if owner and cp.get('owner') and owner['token']==cp['owner']['token']:
                # Keep the last committed state even if a checkpoint write
                # failed or an exception escaped before the next boundary.
                stored['owner']=None;self._store(stored,'released',{})
                cp['owner']=None
