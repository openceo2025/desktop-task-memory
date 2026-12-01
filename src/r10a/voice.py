"""Local voice activity segmentation with bounded buffers and revocable results.

With ``on_segment`` (how R10 uses it), every closed segment is kept: it is
saved with its capture-time screens before any transcription, so a missing or
busy local LLM delays the transcript instead of losing what was said. Without
it, segments wait in a bounded queue and are dropped when it is full.
"""
import io
import queue
import threading
import time
import wave
from collections import deque
from datetime import datetime, timezone, timedelta
from uuid import uuid4

import numpy as np
from .interaction import transcript_quality


class VoiceListener:
    def __init__(self, selector, callback, status=lambda text:None, include_timing=False, on_rejected=None, context_provider=None,on_speech=None,
                 on_segment=None, ready=None):
        self.selector,self.callback,self.status = selector,callback,status
        self.include_timing,self.on_rejected = include_timing,on_rejected
        self.on_speech=on_speech
        self.context_provider=context_provider
        # on_segment(wav, timing) keeps a segment before transcription and returns
        # its record (None: not kept). ready() says whether to transcribe now.
        self.on_segment=on_segment
        self.ready=ready or (lambda:True)
        self.stream = None
        self.generation = 0
        self.queue = queue.Queue(maxsize=3)
        self.segments = queue.Queue()          # unbounded: nothing said is dropped
        self.closed = threading.Event()
        self.worker = threading.Thread(target=self._work,daemon=True,name='r10-voice')
        self.worker.start()
        self.archiver = None
        if on_segment:
            self.archiver = threading.Thread(target=self._archive,daemon=True,name='r10-voice-archive')
            self.archiver.start()

    def start(self):
        if self.closed.is_set():
            raise RuntimeError('Voice listener is closed')
        if self.stream: return
        import sounddevice as sd
        self.generation += 1
        generation = self.generation
        chunks = []; silent = 0; length = 0; voiced = 0; started_at = None
        pre_roll = deque(maxlen=3 if self.include_timing else 0)
        def audio(data,frames,timing,status):
            nonlocal chunks,silent,length,voiced,started_at
            if generation != self.generation: return
            now = time.monotonic()
            block_at = now-frames/16000
            if timing is not None:
                try:
                    latency = float(timing.currentTime)-float(timing.inputBufferAdcTime)
                    if 0 <= latency < 5: block_at = now-latency
                except (AttributeError,TypeError,ValueError): pass
            energy = float(np.sqrt(np.mean(data.astype(np.float32)**2)))
            if energy > 350 or chunks:
                if not chunks:
                    if self.on_speech:self.on_speech()
                    chunks = [block for _,block in pre_roll]
                    length = sum(len(block) for block in chunks)
                    started_at = pre_roll[0][0] if pre_roll else block_at
                    pre_roll.clear()
                chunks.append(data.copy()); length += frames
                if energy > 350: voiced += frames
                silent = silent+frames if energy <= 350 else 0
            else:
                pre_roll.append((block_at,data.copy()))
            if chunks and (silent >= 16000*.7 or length >= 16000*12):
                if voiced >= 16000*.25:
                    buffer = io.BytesIO()
                    with wave.open(buffer,'wb') as wav:
                        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
                        wav.writeframes(np.concatenate(chunks).tobytes())
                    duration=length/16000
                    ended_at=started_at+duration
                    meta={'started_at':started_at,'ended_at':ended_at,
                          'speech_ended_at':ended_at-silent/16000,'duration':duration,
                          'voiced_seconds':voiced/16000,'timing_source':'audio_capture',
                          'started_at_utc':(datetime.now(timezone.utc)-timedelta(seconds=now-started_at)).isoformat(),
                          'segment_id':uuid4().hex}
                    if self.on_segment:
                        self.segments.put_nowait((generation,buffer.getvalue(),meta))
                    else:
                        try: self.queue.put_nowait((generation,buffer.getvalue(),meta))
                        except queue.Full: self.status('音声処理が追いついていません。テキストでも指示できます。')
                chunks=[]; silent=0; length=0; voiced=0; started_at=None
        self.stream = sd.InputStream(samplerate=16000,channels=1,dtype='int16',blocksize=1600,callback=audio)
        try: self.stream.start()
        except Exception:
            self.stream.close(); self.stream=None
            raise

    def _keep(self, generation, wav, meta):
        """Save one segment with its capture-time screens; transcribe now if possible."""
        if self.context_provider:
            meta = {**meta, 'frames': self.context_provider(meta)}
        record = self.on_segment(wav, meta)
        if record is None or generation != self.generation or self.closed.is_set() or self.stream is None:
            return
        if not self.ready():
            self.status('話した内容を保存しました。書き起こしは、ローカルLLMが使えるときに行います。')
            return
        try: self.queue.put_nowait((generation, wav, meta))
        except queue.Full: self.status('話した内容を保存しました。書き起こしは順番に行います。')

    def _archive(self):
        while not self.closed.is_set():
            try: generation,wav,meta = self.segments.get(timeout=.2)
            except queue.Empty: continue
            try: self._keep(generation, wav, meta)
            except Exception as exc: self.status(f'音声の保存: {exc}')
            finally: self.segments.task_done()

    def _work(self):
        while not self.closed.is_set():
            try: generation,wav,timing = self.queue.get(timeout=.2)
            except queue.Empty: continue
            try:
                if generation != self.generation or self.closed.is_set() or self.stream is None: continue
                if self.context_provider and 'frames' not in timing:
                    timing={**timing,'frames':self.context_provider(timing)}
                    if generation != self.generation or self.closed.is_set() or self.stream is None:continue
                text = self.selector.transcribe(wav)
                if not self.closed.is_set() and generation == self.generation and self.stream:
                    reasons=transcript_quality(text,timing['duration'])
                    if reasons:
                        if self.on_rejected: self.on_rejected(text,wav,timing,reasons)
                        self.status('音声認識の確認が必要です: '+', '.join(reasons))
                    elif self.include_timing: self.callback(text.strip(),wav,timing)
                    else: self.callback(text.strip(),wav)
            except Exception as exc:
                if not self.closed.is_set() and generation == self.generation:
                    if self.on_rejected: self.on_rejected('',wav,timing,['transcription_error: '+str(exc)])
                    self.status(f'音声認識: {exc}')
            finally:
                self.queue.task_done()

    def stop(self):
        self.generation += 1
        stream,self.stream = self.stream,None
        try:
            if stream:
                try: stream.stop()
                finally: stream.close()
        finally:
            while True:
                try: self.queue.get_nowait(); self.queue.task_done()
                except queue.Empty: break

    def close(self):
        # Segments already heard are kept even when R10 closes.
        while self.on_segment:
            try: generation,wav,meta = self.segments.get_nowait()
            except queue.Empty: break
            try: self.on_segment(wav, meta)
            except Exception: pass
            finally: self.segments.task_done()
        self.closed.set(); self.stop()
