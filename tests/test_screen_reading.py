"""Reading the text of recorded screens: same words, faster, several at once.

The first night over months of company records (2026-12-08) read 3,192 of
about 9,000 full-HD screens in its hour, one at a time at 0.8 seconds each.
"""
from contextlib import closing
from datetime import datetime, timedelta
import asyncio
import io
import json
import logging
import random
import threading
import time

import pytest
from PIL import Image, ImageDraw, ImageFont

from r10a.grounding import VisualMatch, WindowsOCR
from r10a.knowledge_store import KnowledgeStore
from r10a.nightly import JST, NightlyCoordinator, NightlyDeferred
from r10a.nightly_memory import (OCR_SECONDS, SnapshotPassive, read_screens_ahead, recorded_screens,
                                 screen_readers)
from r10a.knowledge_schema import SourceSnapshot
from r10a.passive import normalized, phrases


def every_pair(matches):
    """The phrase joining as it was before 2026-12-09: every match against every other."""
    matches=[{'text':m['text'],'bbox':list(m['bbox'])} for m in matches if m['text'].strip()]
    unique={(m['text'],tuple(m['bbox'])):m for m in matches}
    values=list(unique.values())
    def contains(a,b):
        x,y,r,s=a['bbox'];i,j,k,l=b['bbox']
        return x<=i and y<=j and r>=k and s>=l and len(a['text'])>len(b['text']) and normalized(b['text']) in normalized(a['text'])
    values=[m for m in values if not any(contains(n,m) for n in values)]
    lines=[]
    for m in sorted(values,key=lambda m:(m['bbox'][1],m['bbox'][0])):
        x,y,r,s=m['bbox'];height=s-y
        line=next((a for a in lines if abs((a[-1]['bbox'][1]+a[-1]['bbox'][3])/2-(y+s)/2)<=max(height,a[-1]['bbox'][3]-a[-1]['bbox'][1])*.45),None)
        if line is None:lines.append([m])
        else:line.append(m)
    result=[]
    for line in lines:
        runs=[]
        for m in sorted(line,key=lambda m:m['bbox'][0]):
            if not runs or m['bbox'][0]-runs[-1][-1]['bbox'][2]>max(24,(m['bbox'][3]-m['bbox'][1])*1.6):runs.append([m])
            else:runs[-1].append(m)
        for run in runs:
            result.append({'text':' '.join(m['text'] for m in run),
                           'bbox':[min(m['bbox'][0] for m in run),min(m['bbox'][1] for m in run),max(m['bbox'][2] for m in run),max(m['bbox'][3] for m in run)]})
    return result


def screen_of_words(rng, *, scale=1, shift=0):
    """Words and the joined runs that contain them, as Windows OCR returns a screen."""
    matches = []
    for row in range(rng.randint(1, 30)):
        top = shift + row * rng.choice((18, 30, 33, 64)) * scale
        left = rng.randint(0, 400)
        for _ in range(rng.randint(1, 8)):
            words = []
            for _ in range(rng.randint(1, 6)):
                width = rng.randint(8, 40) * scale
                text = rng.choice(('勤', '怠', '入力', 'Save', '09:00', '合計', 'A', ' ', '承認', 'ＡＢ', 'ab'))
                words.append({'text': text, 'bbox': (left, top + rng.randint(-2, 2), left + width, top + 16 * scale)})
                left += width + rng.choice((1, 3, 30))
            matches.extend(words)
            if len(words) > 1 and rng.random() < .8:
                matches.append({'text': ''.join(w['text'] for w in words),
                                'bbox': (min(w['bbox'][0] for w in words), min(w['bbox'][1] for w in words),
                                         max(w['bbox'][2] for w in words), max(w['bbox'][3] for w in words))})
            left += rng.randint(20, 200)
    rng.shuffle(matches)
    return matches


@pytest.mark.parametrize('seed', range(40))
def test_joining_words_by_band_gives_what_comparing_every_pair_gave(seed):
    rng = random.Random(seed)
    matches = screen_of_words(rng, scale=rng.choice((1, 1, 2, .5)), shift=rng.choice((0, 0, -40, 3000)))
    assert phrases(matches) == every_pair(matches)


@pytest.mark.parametrize('odd', [
    [{'text': 'ab', 'bbox': (0, 10, 50, 5)}, {'text': 'a', 'bbox': (1, 10, 9, 5)}],                 # bottom above top
    [{'text': 'ab', 'bbox': (0, 0, 50, 9000)}, {'text': 'a', 'bbox': (1, 8000, 9, 8010)}],          # taller than any screen
    [{'text': 'ab', 'bbox': (0, 0., 50, 20.5)}, {'text': 'a', 'bbox': (1, 3.5, 9, 18.)}],           # fractions of a pixel
    [{'text': 'ab', 'bbox': (0, float('nan'), 50, 20)}, {'text': 'a', 'bbox': (1, 3, 9, 18)}],
    [{'text': 'ab', 'bbox': (0, None, 50, 20)}],
    [],
])
def test_boxes_no_screen_reader_returns_are_still_joined_as_before(odd):
    try:
        expected = every_pair(odd)
    except TypeError as error:
        with pytest.raises(TypeError):
            phrases(odd)
        return
    assert phrases(odd) == expected


def real_reader():
    try:
        reader = WindowsOCR()
        reader.read(Image.new('RGB', (64, 32), 'white'))
    except Exception as error:   # no Windows OCR or no Japanese language pack on this machine
        pytest.skip(f'Windows OCR is not available here: {error}')
    return reader


def drawn(seed, size=(1920, 1080)):
    rng = random.Random(seed)
    canvas = Image.new('RGB', size, '#f2f2f5')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 18)
    for row in range(size[1] // 40):
        for column in range(max(1, size[0] // 240)):
            draw.text((16 + column * 240, 8 + row * 40),
                      rng.choice(('勤怠入力', '開始時刻 09:00', '承認待ち', 'Save', '合計 12,340', '部署 設計', '2026/12/08')),
                      font=font, fill='black')
    return canvas


def on_loop(reader, work):
    return asyncio.run_coroutine_threadsafe(work, reader._loop).result(30)


async def bitmaps(reader, image):
    """(what Windows' PNG decoder made of the screen, what is made from its pixels), each as
    (format, alpha mode, width, height, dpi, bytes)."""
    from winsdk.windows.storage.streams import Buffer, DataReader

    def described(bitmap):
        size = bitmap.pixel_width * bitmap.pixel_height * 4
        target = Buffer(size)
        bitmap.copy_to_buffer(target)
        data = bytearray(size)
        DataReader.from_buffer(target).read_bytes(data)
        return (int(bitmap.bitmap_pixel_format), int(bitmap.bitmap_alpha_mode), bitmap.pixel_width,
                bitmap.pixel_height, bitmap.dpi_x, bitmap.dpi_y, bytes(data))

    return described(await reader._decoded(image)), described(reader._pixels(image))


async def through_png(reader, image):
    """How one screen was handed to Windows OCR before 2026-12-09."""
    return reader._matches(await reader._engine.recognize_async(await reader._decoded(image)))


SCREENS = lambda full: (full, full.resize((960, 540)), full.crop((300, 200, 440, 268)), full.crop((5, 7, 1006, 26)),
                        drawn(2, (1366, 768)), full.convert('L'), Image.new('RGB', (200, 80), 'white'))


def test_the_recognizer_is_given_the_bitmap_it_was_always_given():
    """Not a similar picture: the same format, alpha and bytes, so no Windows can read it differently.
    The texts of 3,192 company screens read before the change stay beside those read after it."""
    reader = real_reader()
    for image in SCREENS(drawn(1)):
        before, now = on_loop(reader, bitmaps(reader, image.convert('RGB')))
        assert now[:6] == before[:6]
        assert now[6] == before[6]
    reader.close()


def test_windows_ocr_reads_the_pixels_as_it_read_their_png():
    reader = real_reader()
    read = []
    for image in SCREENS(drawn(1)):
        now = reader.read(image)
        assert now == on_loop(reader, through_png(reader, image))
        read.append(len(now))
    assert read[0] > 300 and read[4] > 100 and read[-1] == 0 and reader._direct
    reader.close()


def test_a_windows_that_refuses_the_pixels_is_given_the_png_as_before(monkeypatch):
    reader = real_reader()
    image = drawn(9)
    expected = reader.read(image)
    refused = []

    def refuse(picture):
        refused.append(picture.size)
        raise OSError('this Windows does not take pixels this way')

    other = reader.spawn()
    monkeypatch.setattr(other, '_pixels', refuse)
    assert other.read(image) == expected and len(expected) > 300
    assert other.read(drawn(10)) and refused == [image.size]      # asked once, then the PNG way from the start
    for each in (reader, other):
        each.close()


def test_readers_made_from_one_reader_read_at_the_same_time_and_agree():
    first = real_reader()
    images = [drawn(seed) for seed in (3, 4, 5, 6)]
    alone = [first.read(image) for image in images]
    team = [first.spawn() for _ in images]
    assert all(reader is not first and reader.language == first.language for reader in team)
    together = [None] * len(images)

    def read(index):
        together[index] = team[index].read(images[index])

    threads = [threading.Thread(target=read, args=(index,)) for index in range(len(images))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert together == alone and all(len(words) > 50 for words in alone)
    for reader in (*team, first):
        reader.close()
        assert reader._loop is None and reader._thread is None
    assert first.read(images[0]) == alone[0]   # a closed reader starts again when asked
    first.close()


def test_a_read_given_up_on_leaves_no_error_from_its_late_result(caplog):
    reader = real_reader()
    image = drawn(7)
    with caplog.at_level(logging.ERROR, logger='asyncio'):
        with pytest.raises(TimeoutError):
            reader.read(image, timeout=.001)
        time.sleep(1.5)                      # Windows finishes the abandoned read meanwhile
        assert len(reader.read(drawn(8))) > 50   # and the reader goes on reading
    assert [record.getMessage() for record in caplog.records] == []
    reader.close()


# -- reading ahead with several readers ------------------------------------------------

class Night:
    """A night's time budget on a clock the test moves."""
    def __init__(self, seconds=3600, stop=lambda: None):
        from r10a.nightly import NightBudget
        self.tick = 0.
        start = datetime(2026, 12, 9, 3, 0, tzinfo=JST)
        self.budget = NightBudget(start + timedelta(seconds=seconds), lambda: start + timedelta(seconds=self.tick),
                                  lambda: self.tick, seconds, stop)
        self.budget.phase = 'build'


def recorded(folder, count, *, same=()):
    """Small distinct screens on disk; `same` repeats an earlier screen's bytes under another name."""
    paths = []
    for index in range(count):
        path = folder / f'screen-{index:03d}.png'
        Image.new('RGB', (40, 24), (index * 7 % 256, index * 13 % 256, 90)).save(path)
        paths.append(str(path))
    for index in same:
        copy = folder / f'again-{index:03d}.png'
        copy.write_bytes((folder / f'screen-{index:03d}.png').read_bytes())
        paths.append(str(copy))
    return paths


def memory_of(folder, name='passive.sqlite3'):
    import hashlib
    from pathlib import Path
    from r10a.passive import PassiveMemory
    passive = PassiveMemory(None, folder / name, None, None)   # no reader: asking it to read fails the test
    passive.asset_hash = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None
    passive.ocr_namespace = 'reader-v1'
    return passive


class Reader:
    """Reads a screen as its first pixel. Records who read what, and whether two read with it at once."""
    def __init__(self, log, *, seconds=0., clock=None, fail=None):
        self.log, self.seconds, self.clock, self.fail = log, seconds, clock, fail or (lambda image, timeout: None)
        self.busy = threading.Lock()
        self.closed = False

    def read(self, image, *, timeout):
        assert self.busy.acquire(blocking=False), 'one reader was asked to read two screens at once'
        try:
            self.log.append((id(self), image.getpixel((0, 0)), timeout))
            if self.clock is not None:
                self.clock.tick += self.seconds
            self.fail(image, timeout)
            return [VisualMatch((2, 3, 30, 20), 1., 'fixture', 'pixel ' + ' '.join(map(str, image.getpixel((0, 0)))))]
        finally:
            self.busy.release()

    def close(self):
        self.closed = True


def cached(passive, path):
    return passive.facts(path, source_hash=passive.asset_hash(path), cache_namespace=passive.ocr_namespace)


def test_reading_ahead_leaves_each_screen_text_where_the_night_looks_for_it(tmp_path):
    paths = recorded(tmp_path, 12, same=(0, 5))
    night, log = Night(), []
    with closing(memory_of(tmp_path)) as passive, closing(memory_of(tmp_path, 'one-by-one.sqlite3')) as alone:
        team = [Reader(log) for _ in range(3)]
        saved = []
        count = read_screens_ahead(passive, [*paths, None, str(tmp_path / 'gone.png')], night.budget, team,
                                   saved=lambda: saved.append(night.budget.progress['screens_read']))
        assert count == 12 == len(log)                       # the two repeated screens are read once
        assert len({reader for reader, _, _ in log}) > 1     # more than one reader took part
        assert all(timeout == OCR_SECONDS for _, _, timeout in log)
        assert night.budget.progress == {'screens_total': 12, 'screens_read': 12}
        assert night.budget.measured['build']['ocr']['calls'] == 12
        alone.ocr = Reader([])
        alone.ocr.read = lambda image, read=alone.ocr.read: read(image, timeout=OCR_SECONDS)
        for path in paths:
            assert cached(passive, path) == cached(alone, path)   # what one-at-a-time reading stores
        assert read_screens_ahead(passive, paths, night.budget, team) == 0 and len(log) == 12
        assert night.budget.progress == {'screens_total': 12, 'screens_read': 12}


def test_the_end_of_the_night_keeps_the_screens_read_so_far(tmp_path):
    from r10a.nightly import BudgetExpired

    paths = recorded(tmp_path, 30)
    night, log = Night(seconds=10), []
    with closing(memory_of(tmp_path)) as passive:
        with pytest.raises(BudgetExpired):
            read_screens_ahead(passive, paths, night.budget, [Reader(log, seconds=1., clock=night)])
        kept = passive.db.execute('SELECT COUNT(*) FROM visual_facts').fetchone()[0]
        assert 0 < kept == night.budget.progress['screens_read'] < 30
        assert night.budget.measured['build']['ocr']['calls'] == kept
        again = Night()
        assert read_screens_ahead(passive, paths, again.budget, [Reader(log)]) == 30 - kept
        assert again.budget.progress == {'screens_total': 30, 'screens_read': 30}


def test_a_read_the_end_of_the_night_cut_short_ends_the_night(tmp_path):
    from r10a.nightly import BudgetExpired

    paths = recorded(tmp_path, 4)
    night, log = Night(seconds=3), []

    def slow(image, timeout):
        night.tick += timeout
        raise TimeoutError

    with closing(memory_of(tmp_path)) as passive:
        with pytest.raises(BudgetExpired):
            read_screens_ahead(passive, paths, night.budget, [Reader(log, fail=slow)])
    assert [timeout for _, _, timeout in log] == [3]


def test_a_screen_that_takes_too_long_gets_one_more_turn_then_the_night_waits(tmp_path):
    paths = recorded(tmp_path, 6)
    night, log, slow_once = Night(), [], []

    def once(image, timeout):
        if image.getpixel((0, 0))[0] == 14 and not slow_once:   # the third screen, the first time only
            slow_once.append(1)
            raise TimeoutError

    with closing(memory_of(tmp_path)) as passive:
        assert read_screens_ahead(passive, paths, night.budget, [Reader(log, fail=once)]) == 6
        assert [pixel[0] for _, pixel, _ in log].count(14) == 2 and log[-1][1][0] == 14   # again after the others

    def always(image, timeout):
        if image.getpixel((0, 0))[0] == 14:
            raise TimeoutError

    log.clear()
    with closing(memory_of(tmp_path, 'stuck.sqlite3')) as passive:
        with pytest.raises(NightlyDeferred, match='screen_reading_timed_out'):
            read_screens_ahead(passive, paths, night.budget, [Reader(log, fail=always)])
        assert passive.db.execute('SELECT COUNT(*) FROM visual_facts').fetchone()[0] == 5   # the others are kept


def test_an_image_that_cannot_be_opened_is_left_to_the_step_that_needs_it(tmp_path):
    paths = recorded(tmp_path, 3)
    broken = tmp_path / 'broken.png'
    broken.write_bytes(b'not a picture')
    night, log = Night(), []
    with closing(memory_of(tmp_path)) as passive:
        assert read_screens_ahead(passive, [str(broken), *paths], night.budget, [Reader(log), Reader(log)]) == 3
        assert night.budget.progress == {'screens_total': 4, 'screens_read': 3, 'screens_unreadable': 1}
        with pytest.raises(Exception):
            cached(passive, str(broken))    # reported there, as before
        # The next night tries it again and counts it again, once.
        assert read_screens_ahead(passive, [str(broken), *paths], night.budget, [Reader(log)]) == 0
        assert night.budget.progress == {'screens_total': 4, 'screens_read': 3, 'screens_unreadable': 1}
        broken.unlink()
        assert read_screens_ahead(passive, [str(broken), *paths], night.budget, [Reader(log)]) == 0
        assert night.budget.progress == {'screens_total': 3, 'screens_read': 3}


def test_stopping_the_night_stops_reading_ahead_and_keeps_what_was_read(tmp_path):
    paths = recorded(tmp_path, 40)
    stop = threading.Event()

    def stopped():
        if stop.is_set():
            raise InterruptedError('stopped by the person')

    night, log = Night(stop=stopped), []

    def after_five(image, timeout):
        if len(log) >= 5:
            stop.set()

    with closing(memory_of(tmp_path)) as passive:
        with pytest.raises(InterruptedError, match='stopped by the person'):
            read_screens_ahead(passive, paths, night.budget, [Reader(log, fail=after_five)])
        kept = passive.db.execute('SELECT COUNT(*) FROM visual_facts').fetchone()[0]
        assert 5 <= kept < 40 and kept == len(log)


def test_the_closed_pc_reads_with_most_processors_and_the_open_app_with_few():
    assert [screen_readers(cpus) for cpus in (1, 4, 8, 12, 24)] == [1, 1, 2, 2, 2]
    assert [screen_readers(cpus, alone=True) for cpus in (1, 4, 8, 12, 24)] == [1, 2, 5, 8, 8]


def test_the_screens_of_a_night_are_before_after_and_at_speech():
    from types import SimpleNamespace
    records = [(None, SimpleNamespace(screenshot_path='b1', raw_event={'outcomes': [{'screenshot_path': 'a1'}, {}]})),
               (None, SimpleNamespace(screenshot_path='b2', raw_event={}))]
    speech = [[{'frames': [{'path': 's1'}]}, {}], [{'frames': []}]]
    assert list(recorded_screens(records, speech)) == ['b1', 'a1', None, 'b2', 's1']
