"""Recovery uses real pixel matching; desktop input is isolated by ReplayDriver."""
from PIL import Image
import numpy as np
import pytest

from r10a.grounding import Grounder
from r10a.native import ReplayDriver
from r10a.runtime import GraphMachine
from r10a.schema import Node, ArgumentBinding as B
from r10a.store import Store


def evidence(folder,seed):
    # Full textured scenes deliberately avoid a shared blank-background shortcut.
    im=Image.fromarray(np.random.default_rng(seed).integers(0,256,(96,128,3),dtype=np.uint8))
    path=folder/f'full-{seed}.png'; im.save(path)
    crop=folder/f'crop-{seed}.png'; im.crop((30,20,90,70)).save(crop)
    return im,path,crop


@pytest.mark.parametrize('outcome_matches',[True,False])
def test_archived_pixels_only_gain_retention_after_verified_recovery(tmp_path,outcome_matches):
    bad,badpath,badcrop=evidence(tmp_path,1)
    good,goodpath,goodcrop=evidence(tmp_path,2)
    raw={'crop_rect':[30,20,60,50],'focus_offset':[30,25]}
    with Store(tmp_path/'db') as store:
        n=store.add_node(Node('click_left',{'target':B.fixed([60,45])},
                         metadata={'crop_rect':[30,20,60,50],'recorded_point':[60,45]},
                         expected={'timeout':0,'threshold':.99}),badpath,badcrop,raw_event=raw)
        archived=store.record_observation(n.id,goodpath,goodcrop,raw_event=raw)
        store.attach_outcome(archived.id,goodpath if outcome_matches else badpath)
        store.soft_delete_observation(archived.id)
        driver=ReplayDriver([good])
        vm=GraphMachine(store,driver,Grounder(scales=(1.,)),approval_mode=lambda:False)
        result=vm.run(n.id,'restore the remembered target')
        assert len(driver.actions)==1
        assert store.list_events(kind='restoration_trial')
        restored=store.get_observation(archived.id)
        if outcome_matches:
            assert result=='completed'
            assert restored.deleted_at is None and restored.retention==1
            assert store.list_events(kind='restoration_effective')
        else:
            assert result=='paused'
            assert restored.deleted_at is not None and restored.retention==0
            assert not store.list_events(kind='restoration_effective')


def test_old_restored_observation_is_not_cut_off_by_newest_eight(tmp_path):
    im,path,crop=evidence(tmp_path,77)
    raw={'crop_rect':[30,20,60,50],'focus_offset':[30,25]}
    with Store(tmp_path/'db') as store:
        n=store.add_node(Node('click_left',{'target':B.fixed([60,45])},
                             metadata={'crop_rect':[30,20,60,50]}),path,crop,raw_event=raw)
        original=store.observations(n.id)[0]
        for i in range(10):
            _,other,part=evidence(tmp_path,100+i)
            store.record_observation(n.id,other,part,raw_event=raw)
        store.soft_delete_observation(original.id)
        store.restore_observation(original.id)
        vm=GraphMachine(store,ReplayDriver([im]),Grounder(scales=(1.,)),approval_mode=lambda:False)
        assert vm.resolve(n,im)['target']==[60,45]
        assert vm.visual_observation.id==original.id
