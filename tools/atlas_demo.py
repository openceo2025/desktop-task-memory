"""Open the real atlas with temporary, synthetic recordings. No real data or AI."""
import argparse
from array import array
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import wave

from audit_nightly import SyntheticScreens, add_job
from PIL import Image, ImageDraw, ImageFont

from r10a.atlas_server import run_atlas
from r10a.embedding import MODEL_ID
from r10a.grounding import VisualMatch
from r10a.knowledge_store import KnowledgeStore
from r10a.nightly_memory import publish_verification_copy
from r10a.store import Store


class FixtureVectors:
    """Deterministic character overlap for this demo, not model output."""
    model_id = MODEL_ID
    dimension = 768

    def encode(self, *, text=None, image=None, **options):
        s = re.sub(r'\s+', '', (text or '').lower().replace('open', '').replace('saved', ''))
        v = [0.] * self.dimension
        for width in (2, 3):
            for i in range(len(s)-width+1):
                value = hashlib.blake2s(s[i:i+width].encode(), digest_size=4).digest()
                v[int.from_bytes(value, 'little') % self.dimension] += 1.
        if not any(v):
            v[767] = 1.
        norm = math.sqrt(sum(x*x for x in v))
        return [x/norm for x in v]


def fixture_font(size):
    # Use a system face when it covers the fixture's Japanese text. Pillow
    # still generates a readable English sample when those fonts aren't present.
    paths = [Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'meiryo.ttc',
             Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
             Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')]
    path = next((p for p in paths if p.is_file()), None)
    return (ImageFont.truetype(str(path), size, index=0), True) if path else (ImageFont.load_default(size=size), False)


class AtlasScreens(SyntheticScreens):
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir()
        self.calls = 0
        self.words = {}

    def screen(self, name):
        title = name.removeprefix('Open ')
        opening = name.startswith('Open ')
        file = self.root/(hashlib.sha256(name.encode()).hexdigest()+'.png')
        image = Image.new('RGB', (440,256), '#eaf4ef')
        paint = ImageDraw.Draw(image)
        font, jp = fixture_font(17)
        mini, _ = fixture_font(9)
        big, _ = fixture_font(20)
        paint.rectangle((0,0,440,52),fill='#17364d')
        paint.rounded_rectangle((16,14,43,41),radius=6,fill='#83dec2')
        paint.ellipse((23,21,36,34),outline='#21434d',width=2)
        paint.text((52,11),'FIELD DESK',font=big,fill='white')
        paint.text((53,35),'SYNTHETIC WORKSPACE / READ-ONLY DEMO',font=mini,fill='#b4c6d8')
        paint.rounded_rectangle((306,17,423,35),radius=6,fill='#345367')
        paint.text((321,20),'FIXTURE ONLY',font=mini,fill='#eef9fa')
        paint.rounded_rectangle((17,67,422,237),radius=9,fill='white',outline='#d3e2df')
        paint.text((36,81),'WORK QUEUE' if opening else 'RECORDED RESULT',font=mini,fill='#4b667d')
        visual_title = title if jp else 'Recorded example '+file.stem[:6].upper()
        paint.rounded_rectangle((35,104,284,140),radius=6,fill='#def3ea' if opening else '#e7effa')
        paint.text((44,109),visual_title,font=font,fill='#16334c')
        paint.text((43,151),'PREVIEW' if opening else 'COMPLETE',font=mini,fill='#2d6e64')
        color = '#62bba3' if opening else '#69a2d4'
        for i, width in enumerate((222,180,245)):
            y=177+14*i
            paint.rounded_rectangle((39,y,39+width,y+6),radius=2,fill='#e6edf5')
            paint.rounded_rectangle((39,y,85+i*11,y+6),radius=3,fill=color)
        paint.rounded_rectangle((309,109,394,201),radius=8,fill='#e9f2f7')
        paint.text((324,120),'RESULT' if not opening else 'INPUT',font=mini,fill='#54768b')
        paint.text((324,142),file.stem[-4:].upper(),font=font,fill='#224459')
        # Synthetic OCR supplies authoritative OCR boxes for these exact pixels.
        self.words[hashlib.sha256(image.tobytes()).digest()] = [
            VisualMatch((44,106,280,138),1.,'fixture',title if not opening else 'Open '+title)]
        image.save(file)
        return file


TASKS = ('倉庫 A の在庫表を開く','倉庫 B の在庫表を開く','入庫の照合表を確認する',
         '会議室の予約表を開く','受付の当番表を確認する','来月の日程を確認する',
         '発送伝票の控えを開く','配送予定の一覧を確認する','追跡番号の一覧を開く',
         '請求明細を確認する','精算のチェック表を開く','月次の支払一覧を確認する')


def build_demo(root):
    """Use actual Store + nightly publisher and its receipt, not alternate JSON."""
    root = Path(root)
    data = root/'data'
    data.mkdir()
    screens = AtlasScreens(root/'drawings')
    now = datetime.now(timezone.utc)
    with Store(data/'memory.sqlite3') as store, closing(KnowledgeStore(data/'knowledge.sqlite3')) as knowledge:
        for ordinal, (index, title) in enumerate(reversed(tuple(enumerate(TASKS)))):
            witness = add_job(store,screens,title,ordinal,
                              date=now-timedelta(minutes=4+index*40))
            if index in (0, 3):
                directory = data/'voice'
                directory.mkdir(exist_ok=True)
                clip = directory/f'fixture-{index}.wav'
                if index==0:
                    tone=array('h',(int(3000*math.sin(2*math.pi*410*i/16000)) for i in range(8800)))
                    with wave.open(str(clip),'wb') as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(16000)
                        wav.writeframes(tone.tobytes())
                segment=f'fixture-voice-{index}'
                payload={'path':str(clip),'clock_id':'synthetic',
                         'timing':{'segment_id':segment,'duration':.55,'started_at_utc':now.isoformat()}}
                store.log_event('voice_original',payload,session_id='synthetic-atlas')
                store.log_event('speech_binding',{'segment_id':segment,'observation_id':witness['expected_steps'][0],
                    'clock_id':'synthetic','relation':'during','gap_seconds':0},session_id='synthetic-atlas')
        report=publish_verification_copy(knowledge,store.path,embedder=FixtureVectors(),ocr=screens,learn_explanations=False)
        if report['state']!='complete':
            raise RuntimeError('Synthetic index publication did not complete: '+report['state'])
    return data


def main():
    parser=argparse.ArgumentParser(description='合成データだけで記憶マップを試す')
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory(prefix='r10-atlas-demo-') as folder:
        data=build_demo(folder)
        print('合成サンプル：記録とベクトルは実データではありません。',flush=True)
        run_atlas(data,open_browser=not args.no_browser)


if __name__=='__main__':
    main()
