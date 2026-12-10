"""Explicit synthetic demonstration and deterministic end-to-end benchmark."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .brand import APP_NAME

from .schema import Node,Edge,ArgumentBinding as B,Primitive,EdgeKind
from .observation import lexical_vector


def screen(value='',saved=False,shift=0):
    image=Image.new('RGB',(960,600),'#eef2f7')
    draw=ImageDraw.Draw(image)
    try: font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    except OSError: font=ImageFont.load_default()
    draw.rectangle((0,0,960,64),fill='#152333')
    draw.text((30,18),f'{APP_NAME} / practice workspace',font=font,fill='white')
    draw.rounded_rectangle((100+shift,140,700+shift,420),radius=15,fill='white',outline='#9eabbc',width=2)
    draw.text((130+shift,165),'Name',font=font,fill='#223344')
    draw.rectangle((130+shift,205,630+shift,255),fill='#fafbfd',outline='#40566c',width=2)
    draw.text((145+shift,216),value,font=font,fill='#253550')
    draw.rounded_rectangle((130+shift,300,290+shift,352),radius=8,fill='#087f72')
    draw.text((180+shift,312),'Save',font=font,fill='white')
    draw.text((330+shift,312),'Saved' if saved else 'Draft',font=font,fill='#087f72' if saved else '#465565')
    return image


def seed_demo(store,folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    before,typed,after=screen(),screen(APP_NAME),screen(APP_NAME,True)
    paths=[]
    for name,image in [('before',before),('typed',typed),('saved',after)]:
        path=folder/f'{name}.png'; image.save(path); paths.append(str(path))
    specs=[('入力欄を選ぶ',Primitive.CLICK_LEFT,{'target':B.fixed([240,230])},paths[0],paths[0],[130,205,500,50]),
           (f'{APP_NAME} と直接入力',Primitive.TYPE_TEXT,{'text':B.fixed(APP_NAME)},paths[0],paths[1],None),
           ('Save ボタンを押す',Primitive.CLICK_LEFT,{'target':B.fixed([210,326])},paths[1],paths[2],[130,300,160,52])]
    nodes=[]
    for index,(label,kind,args,shot,expected,rect) in enumerate(specs):
        point=args.get('target').value if 'target' in args else None
        crop_path=None
        if rect:
            x,y,w,h=rect; crop=Image.open(shot).crop((x,y,x+w,y+h)); crop_path=folder/f'crop-{index}.png'; crop.save(crop_path)
        metadata={'demo':True,'entry':index==0,'crop_rect':rect,'recorded_point':point}
        if index==0: metadata['task_label']='名前を入力して保存する'
        node=Node(kind,args,label=label,embedding=lexical_vector(label),embedding_model='fixed-char-ngram-768-v1',
                  expected={'screenshot_path':expected,'threshold':.99},metadata=metadata)
        raw={'fixture':True,'crop_rect':rect,'focus_offset':[point[0]-rect[0],point[1]-rect[1]] if rect else None}
        nodes.append(store.add_node(node,shot,crop_path,raw_event=raw))
        if index: store.add_edge(Edge(nodes[index-1].id,node.id))
    return nodes,[before,before,typed,after]

