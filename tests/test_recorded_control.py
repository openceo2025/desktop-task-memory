from types import SimpleNamespace
from PIL import Image,ImageDraw
from r10a.passive import locate_recorded_control
from r10a.grounding import Grounder


def test_resized_menu_label_is_unique_inside_selected_window(tmp_path):
    label=Image.new('RGB',(70,25),'white');ImageDraw.Draw(label).text((4,4),'Usage',fill='black')
    path=tmp_path/'label.png';label.save(path)
    target={'label_template':str(path),'label_text':'Usage'}
    image=Image.new('RGB',(850,650),'white')
    image.paste(label,(20,210))  # Same label in another app must be ignored.
    image.paste(label,(460,240))
    grounder=Grounder(ocr=SimpleNamespace(read=lambda image:[]))
    result=locate_recorded_control(image,target,grounder,[400,100,350,500])
    assert result.ok and 460<=result.point[0]<=530
    image.paste(label,(460,350))
    assert not locate_recorded_control(image,target,grounder,[400,100,350,500]).ok


def test_background_label_alone_cannot_be_a_visible_workflow_entry(tmp_path):
    label=Image.new('RGB',(70,25),'white');ImageDraw.Draw(label).text((4,4),'Usage',fill='black')
    path=tmp_path/'label.png';label.save(path)
    image=Image.new('RGB',(850,650),'white');image.paste(label,(20,210))
    result=locate_recorded_control(image,{'label_template':str(path),'label_text':'Usage'},
        Grounder(ocr=SimpleNamespace(read=lambda image:[])),[400,100,350,500])
    assert not result.ok


def test_recorded_cursor_move_stays_in_visible_part_of_relocated_window(tmp_path):
    import pytest
    from r10a.runtime import GraphMachine,NeedHelp
    from r10a.schema import Node,ArgumentBinding
    from r10a.store import Store
    store=Store(tmp_path/'memory.sqlite3')
    try:
        driver=SimpleNamespace(window_rect=lambda:[640,263,974,1039])
        machine=GraphMachine(store,driver,Grounder())
        node=Node('move',{'target':ArgumentBinding.fixed([101,1004])},
                  metadata={'recorded_window_move':[-8,-8,1936,1048]})
        point=machine.resolve(node,Image.new('RGB',(1920,1080),'white'))['target']
        assert 640<=point[0]<1614 and 263<=point[1]<1080
        assert node.args['target'].value==[101,1004]
        node.args['target']=ArgumentBinding.fixed([-20,1004])
        with pytest.raises(NeedHelp):machine.resolve(node,Image.new('RGB',(1920,1080),'white'))
    finally:store.close()
