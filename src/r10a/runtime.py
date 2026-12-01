"""A bounded graph machine: one node, one operation, then explicit transition."""
from __future__ import annotations

import ast
from collections import Counter, OrderedDict
from dataclasses import asdict
import json
import math
import operator
from pathlib import Path
import threading
import time

from PIL import Image
import numpy as np

from .schema import BindingKind, ValueType, PRIMITIVE_ARGUMENTS, validate_value, EdgeKind
from .learning import EdgeLearner
from .model import Candidate
from .conditions import image_similarity


class NeedHelp(RuntimeError):
    def __init__(self, message, code='unresolved'):
        super().__init__(message)
        self.code = code


class NextCandidate(RuntimeError):
    """Yield the current hand to its recall owner without ending the request."""


class _InputPermit:
    """A pause revokes prepared coordinates, including during a primitive."""
    def __init__(self, machine, revision):
        self.machine, self.revision = machine, revision

    def is_set(self):
        if self.machine.cancel.is_set():return True
        if self.machine.next_candidate.is_set():raise NextCandidate('他の候補を探します。')
        if self.machine.paused.is_set() or self.revision != self.machine._pause_revision:
            raise NeedHelp('操作中に一時停止しました。現在の画面を確認してから再度依頼してください。')
        return False

    def set(self):
        self.machine.cancel.set()

    def wait(self, seconds):
        until = time.monotonic() + seconds
        while True:
            if self.is_set():return True
            remaining = until-time.monotonic()
            if remaining<=0:return False
            self.machine.cancel.wait(min(.025,remaining))


def context_key(goal,context=''):
    return goal+'\n'+context if context else goal


class WorkingMemory:
    def __init__(self, capacity=8, byte_limit=8192):
        self.capacity,self.byte_limit = capacity,byte_limit
        self.slots = {}
        self.outputs = OrderedDict()

    def set(self,name,value):
        candidate = dict(self.slots); candidate[name] = value
        if len(candidate) > self.capacity or len(json.dumps([candidate,self.outputs],ensure_ascii=False).encode()) > self.byte_limit:
            raise NeedHelp('作業記憶は8スロット・8KBまでです。')
        self.slots = candidate

    def output(self,node_id,value):
        candidate = OrderedDict(self.outputs)
        candidate[node_id] = value
        while len(candidate)>self.capacity: candidate.popitem(last=False)
        while len(json.dumps([self.slots,candidate],ensure_ascii=False).encode()) > self.byte_limit and len(candidate)>1:
            candidate.popitem(last=False)
        if len(json.dumps([self.slots,candidate],ensure_ascii=False).encode()) > self.byte_limit:
            raise NeedHelp('出力が作業記憶を超えます。')
        self.outputs = candidate

    def expression(self,text):
        if len(text) > 300: raise ValueError('Expression too long')
        tree = ast.parse(text,mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 40: raise ValueError('Expression too complex')
        binary = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
                  ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
        def visit(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float,str,bool): return n.value
            if isinstance(n,ast.Name): return self.slots[n.id]
            if isinstance(n,(ast.List,ast.Tuple)): return [visit(x) for x in n.elts]
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                value = visit(n.operand)
                if type(value) not in (int,float): raise ValueError('Numeric unary only')
                return value if isinstance(n.op,ast.UAdd) else -value
            if isinstance(n,ast.BinOp) and type(n.op) in binary:
                a,b = visit(n.left),visit(n.right)
                if type(a) not in (int,float) or type(b) not in (int,float): raise ValueError('Numeric arithmetic only')
                result = binary[type(n.op)](a,b)
                if not math.isfinite(result) or abs(result)>1e12: raise ValueError('Arithmetic bound exceeded')
                return result
            raise ValueError('Only bounded arithmetic, slot names and literal lists are allowed')
        return visit(tree.body)


class GraphMachine:
    def __init__(self,store,driver,grounder,selector=None,emit=lambda kind,payload:None,
                 approve=lambda node,args:False, approval_mode=lambda:True, allowed=lambda:True,
                 presentation=None):
        self.store,self.driver,self.grounder,self.selector = store,driver,grounder,selector
        self.emit,self.approve,self.approval_mode,self.allowed = emit,approve,approval_mode,allowed
        self.cancel = threading.Event()
        self.next_candidate = threading.Event()
        self.paused = threading.Event()
        self._pause_revision = 0
        self.presentation = presentation
        self.preview_seconds = .65
        self.supervised_rem=False
        self._input_prepared = False
        self._held_inputs = set()
        self._gesture_interrupted = False
        self.memory = WorkingMemory()
        self.visits = Counter()
        self.learner = EdgeLearner(store)
        self.current = None
        self.last_edge = None
        self.history = []
        self.session_id = ''
        self.goal = ''
        self.context = ''
        self.revision = 0
        self.max_steps,self.max_visits = 1024,4
        self.screen_offset = [0,0]
        self.screen_transform = None
        self.restored_images = []
        self.approval_image = None
        self.visual_observation = None
        self.visual_focus=None
        self.postconditions_tainted = False
        self.route_nodes = {}
        self.route_edges = None
        self.gestures = {}
        self.route_learner = None
        self.traversed_edges = []
        self.route_learning_context = ''

    def node(self,node_id):
        return self.route_nodes.get(node_id) or self.store.get_node(node_id)

    def outgoing(self,node_id):
        return self.store.outgoing(node_id) if self.route_edges is None else self.route_edges.get(node_id,[])

    def window_rect(self):
        method=getattr(self.driver,'window_rect',None)
        rect=method() if method else None
        # Windows reports minimized foreground windows around (-32000,-32000).
        # This is not a usable current-screen search rectangle.
        if rect and (rect[0]<=-30000 or rect[1]<=-30000 or rect[2]<=0 or rect[3]<=0):return None
        return rect

    def learn_result(self,edge_id,success,**kwargs):
        if self.route_edges is not None or str(edge_id).startswith('inferred-'):
            self._emit('route_transition_result',{'edge_id':edge_id,'success':success,**kwargs})
        else:self.learner.record_result(edge_id,success,**kwargs)

    def _emit(self,kind,payload):
        self.store.log_event(kind,payload,session_id=self.session_id)
        self.emit(kind,payload)

    def evidence(self,image):
        self.check()
        path=self.store.asset_dir/f'.run-{time.monotonic_ns()}.png'
        try:
            image.save(path)
            return self.store.import_image(path)
        finally:
            path.unlink(missing_ok=True)

    def stop(self):
        self.cancel.set()
        self.paused.clear()
        # The action loop observes cancellation before the driver lock is released.
        self.driver.release_all()

    def check(self):
        if self.cancel.is_set() or not self.allowed(): raise InterruptedError('停止しました。')
        if self.next_candidate.is_set():raise NextCandidate('他の候補を探します。')
        while self.paused.is_set():
            if self.cancel.wait(.05) or not self.allowed(): raise InterruptedError('停止しました。')
            if self.next_candidate.is_set():raise NextCandidate('他の候補を探します。')
        if self._gesture_interrupted:
            raise NeedHelp('押下中の操作を一時停止して解放しました。現在の画面から再開してください。')

    def pause(self):
        self._pause_revision += 1
        self.paused.set()
        if self._held_inputs:
            self._gesture_interrupted = True
            self.driver.release_all()

    def resume(self):
        self.paused.clear()

    def _present(self, kind, payload=None, *, cleanup=False):
        if self.presentation is None:
            return False
        return self.presentation(kind, payload or {}, self.check, cleanup=cleanup)

    def capture(self):
        if self._input_prepared or self.presentation is None:
            image=self.driver.capture();image.info['r10_capture_completed_at']=time.monotonic();return image
        self._present('prepare_capture')
        try:
            self.check()
            image=self.driver.capture();image.info['r10_capture_completed_at']=time.monotonic();return image
        finally:
            self._present('restore', cleanup=True)

    def _restore_presentation(self):
        if self._input_prepared:
            self._input_prepared = False
            self._present('restore', cleanup=True)

    def _prepare_action(self, node, before, args):
        """Show actual intent, await approval, then re-ground with overlays hidden."""
        approved = self.approval_mode() or node.requires_approval
        self.current_step_id = f'{self.session_id}:{time.monotonic_ns()}'
        for attempt in range(3):
            self.check()
            pause_revision = self._pause_revision
            payload = {'node_id': node.id, 'label': node.label, 'primitive': node.primitive.value,
                       'args': args, 'image_path': self.evidence(before),
                       'focus':self.visual_focus,'step_id':self.current_step_id,'step':len(self.history)+1}
            if self.supervised_rem:
                payload.update(rem=True,goal=self.goal,preview_seconds=2.,
                    declaration='ここをクリックします。2秒待ちます。' if node.primitive.value in ('click_left','click_right','double_click','mouse_down') else 'この操作を行います。2秒待ちます。')
            self._emit('action_preview',payload)
            visible = self._present('preview', payload)
            if visible:
                until = time.monotonic() + (max(2.,self.preview_seconds) if self.supervised_rem else self.preview_seconds)
                while time.monotonic() < until:
                    self.check()
                    self.cancel.wait(.025)
            self.approval_image = before
            if approved and not self.approve(node, args):
                raise InterruptedError('承認されなかったため停止しました。')
            self.check()
            # Headless callers retain their original capture semantics. A UI
            # preview/approval can take arbitrarily long and always needs a refresh.
            if not visible and not approved:
                return before, args, approved
            self._present('prepare_input',{'point':args.get('target',args.get('start'))})
            self._input_prepared = True
            fresh = self.driver.capture()
            fresh.info['r10_capture_completed_at']=time.monotonic()
            current = self.resolve(node, fresh)
            self.preflight(node)
            self.check()
            if pause_revision != self._pause_revision:
                self._restore_presentation()
                before,args = self.capture(),current
                args = self.resolve(node,before)
                continue
            if current == args or (not visible and 'subject_context_guard' not in node.metadata):
                return fresh, current, approved
            self._restore_presentation()
            before, args = fresh, current
        raise NeedHelp('予告後に操作対象が繰り返し変わったため、入力を止めました。')

    def _visual(self,node,image,observations=None,archived=False,knowledge_cold=False):
        example=node.metadata.get('rem_visual_example')
        if example:
            if not self.supervised_rem and not node.metadata.get('rem_example_verified'):
                raise NeedHelp('教えられた画像は成功を確認するまでREM練習専用です。')
            import hashlib
            if hashlib.sha256(Path(example['template']).read_bytes()).hexdigest()!=example['sha256']:
                raise NeedHelp('教えられた対象画像が変更されています。')
            with Image.open(example['template']) as patch:
                patch=patch.convert('RGB')
                found=self.grounder.locate(image,template=patch,expected=node.metadata.get('rem_point_hint'))
                if not found.ok:raise NeedHelp('教わった対象を現在画面で一意に確認できません。')
                x,y,r,b=found.bbox
                point=[round(x+example['offset'][0]*(r-x)/patch.width),round(y+example['offset'][1]*(b-y)/patch.height)]
            self.visual_observation=self.store.get_observation(node.metadata['route_observation_id'])
            self.visual_focus=[x,y,r-x,b-y]
            self._emit('focus',{'focus':[x,y,r-x,b-y],'target':point,'confidence':found.confidence})
            if not self._input_prepared:self._present('look',{'image_path':self.evidence(image),'focus':[x,y,r-x,b-y],'note':'教わった既存ノードの対象を確認しています。'})
            return point
        examples=node.metadata.get('knowledge_exemplars')
        if observations is None and examples:
            ids=[e['source_observation_id'] for e in examples if e['state']==('cold' if knowledge_cold else 'active')]
            observations=[self.store.get_observation(obs_id) for obs_id in ids]
            observations=[o for o in observations if o and not o.deleted_at]
        observations = self.store.observations(node.metadata.get('original_node_id',node.id)) if observations is None else observations
        matches = []
        seen=set()
        for obs in sorted(observations,key=lambda o:(o.retention,o.created_at),reverse=True):
            if not examples and node.metadata.get('route_observation_id') and obs.id!=node.metadata['route_observation_id']:continue
            if not obs.crop_path: continue
            identity=(obs.screenshot_path,obs.crop_path)
            if identity in seen: continue
            seen.add(identity)
            template = Image.open(obs.crop_path).convert('RGB')
            rect=obs.raw_event.get('crop_rect') or node.metadata.get('crop_rect')
            offset = obs.raw_event.get('focus_offset') or [template.width/2,template.height/2]
            # A blank field can have horizontal borders but no identifiable X
            # position. Grow from original pixels until context identifies it.
            variants=[(template,offset,rect)]
            inferred=node.metadata.get('inferred_grounding')
            masks=node.metadata.get('visual_ignore_rects')
            if inferred and inferred.get('source_observation_id')==obs.id and not masks:
                from .passive import locate_recorded_control
                window=self.window_rect()
                if not window:continue
                found=locate_recorded_control(image,inferred,self.grounder,window)
                if not found.ok:continue
                left,top,right,bottom=found.bbox
                matches.append((found.confidence,list(found.point),[left,top,right-left,bottom-top],None,obs))
                continue
            if rect and not inferred and not masks:
                original=Image.open(obs.screenshot_path).convert('RGB')
                px,py=rect[0]+offset[0],rect[1]+offset[1]
                for factor in (2,4):
                    x0=max(0,round(px-template.width*factor/2)); y0=max(0,round(py-template.height*factor/2))
                    x1=min(original.width,round(px+template.width*factor/2)); y1=min(original.height,round(py+template.height*factor/2))
                    variants.append((original.crop((x0,y0,x1,y1)),[px-x0,py-y0],[x0,y0,x1-x0,y1-y0]))
            for variant_index,(patch,focus,source_rect) in enumerate(variants):
                self.check()
                found = self.grounder.locate(image,template=patch,expected=node.metadata.get('recorded_point'),
                                             **({'ignore_rects':masks} if masks else {}))
                if found.point is None:
                    if (variant_index==0 and not inferred and not masks and rect and
                        hasattr(self.selector,'match_images') and hasattr(self.grounder,'candidates')):
                        from .visual_choice import VisualChoiceGrounder
                        focused=VisualChoiceGrounder(self.grounder,self.selector,emit=self._emit,check=self.check).locate(
                            image,template,offset,node_id=node.id,observation_id=obs.id)
                        if focused.point is not None:
                            left,top,right,bottom=focused.bbox
                            a,b,c,d=focused.source_box
                            sx,sy=(right-left)/(c-a),(bottom-top)/(d-b)
                            transform=(sx,sy,left-(rect[0]+a)*sx,top-(rect[1]+b)*sy)
                            matches.append((focused.confidence,list(focused.point),[left,top,right-left,bottom-top],transform,obs))
                            break
                    continue
                left,top,right,bottom = found.bbox
                sx,sy=(right-left)/patch.width,(bottom-top)/patch.height
                point = [round(left+focus[0]*sx),round(top+focus[1]*sy)]
                transform=(sx,sy,left-source_rect[0]*sx,top-source_rect[1]*sy) if source_rect else None
                matches.append((found.confidence,point,[left,top,right-left,bottom-top],transform,obs))
                break
        if not matches and node.metadata.get('target_text') and not node.metadata.get('inferred_grounding'):
            found = self.grounder.locate(image,text=node.metadata['target_text'])
            if found.point is not None:
                x,y,x1,y1 = found.bbox
                matches.append((found.confidence,list(found.point),[x,y,x1-x,y1-y],None,None))
        if not matches:
            if examples and not knowledge_cold and any(e['state']=='cold' for e in examples):
                self._emit('knowledge_restoration_trial',{'node_id':node.id,'knowledge_revision':node.metadata.get('knowledge_revision'),
                            'reason':'active_exemplars_could_not_ground'})
                return self._visual(node,image,archived=archived,knowledge_cold=True)
            if not archived and not node.metadata.get('knowledge_revision'):
                deleted=[o for o in self.store.observations(node.metadata.get('original_node_id',node.id),include_deleted=True) if o.deleted_at]
                if deleted:
                    self._emit('restoration_trial',{'node_id':node.id,'reason':'active_images_could_not_ground','images':len(deleted)})
                    return self._visual(node,image,deleted,archived=True)
            raise NeedHelp('覚えた対象を現在の画面で一意に見つけられません。対象を見える位置へ戻してください。')
        best = max(matches,key=lambda item:item[0])
        if any(math.dist(best[1],other[1])>18 and abs(best[0]-other[0])<.04 for other in matches):
            raise NeedHelp('保存画像が異なる対象を示しています。人の確認が必要です。')
        self.screen_transform=best[3]
        self.visual_observation=best[4]
        self.visual_focus=best[2]
        self._emit('focus',{'focus':best[2],'target':best[1],'confidence':best[0]})
        if not self._input_prepared:
            self._present('look',{'image_path':self.evidence(image),'focus':best[2],'note':'この領域で操作対象を確認しています。'})
        return best[1]

    def resolve(self,node,image):
        args = {}
        required,optional = PRIMITIVE_ARGUMENTS[node.primitive]
        for name,binding in node.args.items():
            if binding.kind == BindingKind.FIXED: value = binding.value
            elif binding.kind == BindingKind.SLOT:
                if binding.value not in self.memory.slots: raise NeedHelp(f'変数 {binding.value} を指定してください。')
                value = self.memory.slots[binding.value]
            elif binding.kind == BindingKind.NODE_OUTPUT:
                ref = binding.value
                try: value = self.memory.outputs[ref['node_id']][ref['key']]
                except KeyError as exc: raise NeedHelp('参照したノード出力は作業記憶にありません。') from exc
            elif binding.kind == BindingKind.EXPRESSION: value = self.memory.expression(binding.value)
            elif binding.kind == BindingKind.VISION:
                desc = binding.value or {}
                template = Image.open(desc['template']).convert('RGB') if desc.get('template') else None
                region=desc.get('region')
                x=y=0
                picture=image
                if region:
                    x,y,w,h=region
                    if desc.get('normalized_region'):
                        x,w=x*image.width,w*image.width; y,h=y*image.height,h*image.height
                    if x<0 or y<0 or w<=0 or h<=0 or x+w>image.width or y+h>image.height:
                        raise NeedHelp('視覚探索の領域が画面の外です。')
                    x,y=round(x),round(y)
                    picture=image.crop((x,y,round(x+w),round(y+h)))
                found = self.grounder.locate(picture,template=template,text=desc.get('text',''))
                if not found.point: raise NeedHelp(found.reason)
                offset=desc.get('offset',[0,0])
                validate_value(offset,ValueType.POINT)
                value = [found.point[0]+x+offset[0],found.point[1]+y+offset[1]]
            else: raise ValueError('Unknown binding')
            validate_value(value,required.get(name,optional.get(name)))
            if name in ('duration','seconds','interval') and not 0 <= value <= 300: raise ValueError('Duration outside 0..300 seconds')
            if name == 'button' and value not in ('left','right','middle'): raise ValueError('Invalid button')
            args[name] = value
        pointer = 'target' if 'target' in args else 'start' if 'start' in args else None
        gesture=node.metadata.get('gesture_binding')
        if gesture:
            from .workflow import locate_tab
            from .conditions import check
            if gesture['phase']=='start':
                window=self.window_rect()
                if not check({'role':'ready','browser_host':gesture['host']},image,self.grounder,window_rect=window)['matched']:
                    raise NeedHelp('タブを移動するページのURLを確認できません。')
                point=locate_tab(image,gesture['anchor'],window)
                if point is None:raise NeedHelp('対象のタブを画面から一意に確認できません。')
                destination=[window[0]+gesture['destination'][0],window[1]+gesture['destination'][1]]
                self.gestures[gesture['id']]={'start':point,'end':destination,'window':window}
                args['target']=point
            else:
                state=self.gestures.get(gesture['id'])
                if state is None or self.window_rect()!=state['window']:
                    raise NeedHelp('タブ操作の開始状態がありません。停止します。')
                a,b=gesture['original_start'],gesture['original_end'];target=args.get('target')
                if target is None:raise NeedHelp('記録したドラッグ位置がありません。')
                fraction=(target[0]-a[0])/(b[0]-a[0])
                if not -.1<=fraction<=1.1:raise NeedHelp('記録したドラッグが範囲を超えています。')
                args['target']=[round(state['start'][0]+fraction*(state['end'][0]-state['start'][0])),
                                round(state['start'][1]+fraction*(state['end'][1]-state['start'][1]))]
            return args
        departure=node.metadata.get('cursor_departure')
        if departure:
            window=self.window_rect();source=departure['window'];target=args.get('target')
            state=self.gestures.get(departure['gesture_id'])
            if not window or not target or not state or window!=state['window']:
                raise NeedHelp('タブ操作後の移動元ウィンドウを確認できません。')
            args['target']=[round(window[j]+(target[j]-source[j])*window[j+2]/source[j+2]) for j in (0,1)]
            return args
        field_click=node.metadata.get('field_click_guard')
        if field_click:
            from .field_evidence import locate
            rect=locate(image,self.window_rect(),self.grounder,field_click['field'])
            if rect is None:raise NeedHelp('記録した役割の入力欄を一意に見つけられません。')
            x,y,w,h=rect;ox,oy=field_click['offset'];args['target']=[round(x+w*ox),round(y+h*oy)]
            return args
        source=node.metadata.get('recorded_window_move')
        if source:
            window=self.window_rect();target=args.get('target')
            if not window or not target or not (source[0]<=target[0]<source[0]+source[2] and source[1]<=target[1]<source[1]+source[3]):
                raise NeedHelp('記録した移動が対象ウィンドウの中にありません。')
            left=max(0,window[0]);top=max(0,window[1]);right=min(image.width,window[0]+window[2]);bottom=min(image.height,window[1]+window[3])
            if right<=left or bottom<=top:raise NeedHelp('対象ウィンドウが画面の外です。')
            args['target']=[round(left+(target[0]-source[0])*(right-left-1)/source[2]),round(top+(target[1]-source[1])*(bottom-top-1)/source[3])]
            return args
        if pointer and node.metadata.get('crop_rect') and node.args[pointer].kind == BindingKind.FIXED and pointer not in node.metadata.get('visual_rebind_disabled',[]):
            point = self._visual(node,image)
            old = args[pointer]
            args[pointer] = point
            self.screen_offset = [point[0]-old[0],point[1]-old[1]]
            if node.primitive.value == 'drag':
                # Preserve the observed displacement. Separate dynamic end binding can override it.
                if node.args['end'].kind == BindingKind.FIXED:
                    args['end'] = [b+(n-a) for a,b,n in zip(old,args['end'],point)]
        return args

    def _mark_changed_arguments(self,node,args):
        """Old pixels cannot verify newly parameterized values or their effects."""
        reference=node.metadata.get('recorded_args')
        observations=self.store.observations(node.metadata.get('original_node_id',node.id))
        if node.metadata.get('route_observation_id'):
            observations=[o for o in observations if o.id==node.metadata['route_observation_id']]
        if reference is None and observations:
            reference=observations[0].raw_event.get('args')
        dynamic=any(b.kind!=BindingKind.FIXED for b in node.args.values())
        if reference is None:
            changed=dynamic or bool(node.metadata.get('argument_revisions'))
        else:
            comparable=dict(args); original=dict(reference)
            # Image matching explicitly accounts for a relocated/scaled target.
            if self.visual_observation:
                for name in ('target','start','end'):
                    comparable.pop(name,None); original.pop(name,None)
            changed=comparable!=original
        if changed: self.postconditions_tainted=True

    def candidate_label(self,node):
        values={}
        for name,binding in node.args.items():
            if binding.kind==BindingKind.SLOT:
                values[name]=self.memory.slots.get(binding.value,f'未指定変数:{binding.value}')
            elif binding.kind==BindingKind.EXPRESSION:
                try: values[name]=self.memory.expression(binding.value)
                except (KeyError,ValueError,TypeError): values[name]='計算値未確定'
            elif binding.kind==BindingKind.NODE_OUTPUT:
                values[name]='前ノード出力'
        return node.label+(' / 今回の引数: '+json.dumps(values,ensure_ascii=False) if values else '')

    def condition(self,condition):
        if not condition: return True
        if 'visual' in condition:
            if set(condition)-{'visual','negate'}: return False
            from .conditions import check
            self.check()
            result=check(condition['visual'],self.capture(),self.grounder,self.screen_transform,self.window_rect())
            self._emit('visual_condition',{'condition':condition,**result})
            return not result['matched'] if condition.get('negate') else result['matched']
        if set(condition)-{'slot','op','value'}: return False
        if condition.get('slot') not in self.memory.slots: return False
        actual,wanted = self.memory.slots[condition['slot']],condition.get('value')
        op = condition.get('op','eq')
        if op == 'eq': return actual == wanted
        if op == 'neq': return actual != wanted
        if op == 'contains': return isinstance(actual,(str,list,dict)) and wanted in actual
        return False

    def choose(self,edges,image):
        edges = [e for e in edges if self.condition(e.condition) and self.visits[e.target] < self.visit_limit(self.node(e.target))]
        if not edges: return None
        key = context_key(self.goal,self.context)
        priors = (self.route_learner.probabilities(edges,self.route_nodes,self.route_learning_context) if self.route_learner
                  else self.learner.probabilities(edges,context=key))
        pinned = next((e for e in edges if priors.get(e.id)==1. and len(edges)>1),None)
        gesture_continuation=False
        if len(edges)==1 and not self.context and any(kind=='mouse' for kind,_ in self._held_inputs):
            source,target=self.node(edges[0].source),self.node(edges[0].target)
            a,b=source.metadata.get('gesture_binding',{}),target.metadata.get('gesture_binding',{})
            gesture_continuation=bool(a.get('id') and a.get('id')==b.get('id')
                and a.get('phase') in ('start','move') and b.get('phase') in ('move','end')
                and source.metadata.get('knowledge_revision')
                and source.metadata.get('knowledge_revision')==target.metadata.get('knowledge_revision')
                and source.metadata.get('knowledge_procedure_id')==target.metadata.get('knowledge_procedure_id'))
        if pinned or gesture_continuation or (len(edges)==1 and self.selector is None and not self.context):
            edge = pinned or edges[0]
            self._emit('choice',{'source':'learned_edge' if pinned else 'witnessed_gesture_continuation' if gesture_continuation else 'sole_directed_edge',
                'candidates':[{'edge_id':e.id,'node_id':e.target,'label':self.node(e.target).label,
                               'probability':priors[e.id]} for e in edges], 'selected':edge.target})
            return edge
        if self.selector is None: raise NeedHelp('分岐の判断にはローカルSLM接続が必要です。')
        edges = sorted(edges,key=lambda e:priors[e.id],reverse=True)[:9]
        candidates = [Candidate(e.id,self.candidate_label(self.node(e.target)),max(1e-8,priors[e.id])) for e in edges]
        candidates += [Candidate('ASK','ASK: 人間に確認して停止する',.1),Candidate('GIVEUP','GIVEUP: 達成できないため停止する',.01)]
        result = self.selector.select(self.goal,candidates,context=self.context,image=image)
        self.check()
        self._emit('choice',{'source':result.source,'candidates':[
            {'edge_id':c.id,'node_id':next((e.target for e in edges if e.id==c.id),c.id),'label':c.label,
             'probability':result.probabilities.get(c.id)} for c in candidates],
             'selected':result.selected_id,'raw_logprobs':result.raw_logprobs,'latency_ms':result.latency_ms})
        if result.uncertain or result.selected_id in ('ASK','GIVEUP',None):
            raise NeedHelp(result.error or '次の操作について人の指示を待っています。')
        return next(e for e in edges if e.id == result.selected_id)

    def verify(self,node,before=None):
        expected = node.expected
        explicit_contract=node.metadata.get('expected_for_bindings')
        current_contract={name:asdict(binding) for name,binding in node.args.items()}
        if self.postconditions_tainted and explicit_contract!=current_contract:
            self.check()
            return {'state':'unverified','reason':'argument values changed; original fixed-value pixels are not a valid postcondition',
                    'image_path':self.evidence(self.capture())}
        if expected.get('visual'):
            result=self.await_visual(expected['visual'],node.id,node.metadata.get('route_readiness_alternative'))
            return {'state':'matched' if result['matched'] else 'mismatch',**result,
                    'verification':'visual_completion_condition'}
        selected=self.visual_observation
        if selected and selected.raw_event.get('outcomes') and explicit_contract!=current_contract:
            expected={**expected,'screenshot_path':selected.raw_event['outcomes'][-1]['screenshot_path']}
        if not expected.get('screenshot_path'):
            self.check()
            return {'state':'unverified','reason':'no recorded postcondition','image_path':self.evidence(self.capture())}
        target = Image.open(expected['screenshot_path']).convert('RGB')
        transition=None;stable_transition=0;previous_transition=None
        if (before is not None and selected and node.metadata.get('memory_hypothesis') and
                node.primitive.value in ('click_left','double_click','scroll')):
            raw=selected.raw_event;end=raw.get('action_ended_at');start=raw.get('action_started_at');captured=raw.get('before_captured_at')
            witnessed=[o for o in raw.get('outcomes',[]) if o['screenshot_path']==expected['screenshot_path']
                       and isinstance(o.get('captured_at'),(int,float)) and isinstance(end,(int,float))
                       and end+.1<=o['captured_at']<=end+5]
            if witnessed and captured is not None and start is not None and captured<=start<=end:
                from .transition import ViewportTransition
                with Image.open(selected.screenshot_path) as original:
                    transition=ViewportTransition(original,target,before,raw.get('crop_rect'))
        region = expected.get('region')
        change_mask = None
        if region is None:
            # Score the expected visual change itself, not a mostly unchanged desktop.
            observations = self.store.observations(node.metadata.get('original_node_id',node.id))
            if observations:
                previous = Image.open((selected or observations[-1]).screenshot_path).convert('RGB')
                if previous.size == target.size:
                    delta = np.max(np.abs(np.asarray(previous,dtype=np.int16)-np.asarray(target,dtype=np.int16)),axis=2)
                    window=node.metadata.get('window_rect')
                    if window:
                        wx,wy,ww,wh=map(int,window)
                        scoped=np.zeros_like(delta)
                        scoped[max(0,wy):min(target.height,wy+wh),max(0,wx):min(target.width,wx+ww)]=delta[max(0,wy):min(target.height,wy+wh),max(0,wx):min(target.width,wx+ww)]
                        delta=scoped
                    change_mask=delta>24
                    yy,xx = np.nonzero(delta>24)
                    if len(xx)>12:
                        x0,y0,x1,y1 = max(0,int(xx.min())-4),max(0,int(yy.min())-4),min(target.width,int(xx.max())+5),min(target.height,int(yy.max())+5)
                        region = [x0,y0,x1-x0,y1-y0]
                    elif node.metadata.get('crop_rect'):
                        region = node.metadata['crop_rect']
        deadline = time.monotonic()+min(float(expected.get('timeout',2)),10)
        score = 0
        while True:
            self.check()
            actual = self.capture()
            if region:
                x,y,w,h=map(int,region); dx,dy=self.screen_offset
                expected_crop=target.crop((x,y,x+w,y+h))
                if self.screen_transform:
                    sx,sy,tx,ty=self.screen_transform
                    box=(round(x*sx+tx),round(y*sy+ty),round((x+w)*sx+tx),round((y+h)*sy+ty))
                    actual_crop=actual.crop(box).resize(expected_crop.size,Image.Resampling.LANCZOS)
                else:
                    actual_crop=actual.crop((x+dx,y+dy,x+w+dx,y+h+dy))
                mask=change_mask[y:y+h,x:x+w] if change_mask is not None else None
                if mask is not None and np.count_nonzero(mask)>12 and expected_crop.size==actual_crop.size:
                    difference=np.abs(np.asarray(expected_crop,dtype=np.float32)-np.asarray(actual_crop,dtype=np.float32))
                    score=max(0.,1.-float(np.mean(difference[mask]))/255.)
                else:
                    score=image_similarity(expected_crop,actual_crop)
            else:
                score = image_similarity(target,actual)
            from .transition import detail_similarity
            detail=detail_similarity(expected_crop,actual_crop,mask) if region else detail_similarity(target,actual)
            score=min(score,detail)
            if score >= float(expected.get('threshold',.88)):
                if selected and selected.deleted_at and selected.raw_event.get('outcomes'):
                    self.check()
                    restored=self.store.restore_observation(selected.id,effective=True)
                    self.restored_images.append(restored.id)
                    self._emit('restoration_effective',{'node_id':node.id,'observation_id':restored.id,
                               'retention':restored.retention,'evidence':'active grounding failed; archived grounding and expected outcome matched'})
                return {'state':'matched','similarity':score,'image_path':self.evidence(actual)}
            if time.monotonic() >= deadline:
                return {'state':'mismatch','similarity':score,'cause':'screen_changed','image_path':self.evidence(actual)}
            if transition:
                proof=transition.check(actual);self.check()
                consistent=previous_transition is not None and sum(any(
                    math.dist(a['point'],b['point'])<14 and math.dist(a['current_point'],b['current_point'])<14
                    for b in previous_transition.get('anchors',[])) for a in proof.get('anchors',[]))>=2
                stable_transition=(stable_transition+1 if consistent else 1) if proof['matched'] else 0
                previous_transition=proof if proof['matched'] else None
                if stable_transition>=2:
                    return {'state':'ready',**proof,'matched':False,'viewport_verified':True,
                            'stable_frames':stable_transition,'source_observation_id':selected.id,
                            'image_path':self.evidence(actual)}
            self.cancel.wait(.15)

    def await_visual(self,condition,node_id,alternative=None):
        from .conditions import check,validate
        validate(condition)
        deadline=time.monotonic()+float(condition.get('timeout',5))
        consecutive=0
        previous_match=None
        while True:
            self.check()
            picture=self.capture()
            window=self.window_rect()
            result=check(condition,picture,self.grounder,self.screen_transform,window)
            subject_context=condition.get('subject_context') or condition.get('witnessed_context')
            if result['matched'] and subject_context:
                from .subject_request import request_matches_context
                if not request_matches_context(self.goal,subject_context):
                    result={**result,'matched':False,'confidence':0.,'reason':'different_requested_subject'}
            match_key='condition'
            if not result['matched'] and alternative and condition.get('role')=='viewport' and alternative.get('role')=='ready':
                other=check(alternative,picture,self.grounder)
                if other['matched']:result={**other,'reason':'goal_control_already_visible'};match_key='goal_control'
            if match_key!=previous_match:consecutive=0
            previous_match=match_key
            consecutive=consecutive+1 if result['matched'] else 0
            if consecutive>=int(condition.get('stable_frames',2)) or time.monotonic()>=deadline:
                result['matched']=consecutive>=int(condition.get('stable_frames',2))
                result['image_path']=self.evidence(picture)
                result['window_rect']=window
                from .skill_effects import subject_verification
                result['subject_verification']=subject_verification(condition.get('subject_context') or condition.get('witnessed_context'))
                self._emit('visual_wait',{'node_id':node_id,'role':condition.get('role','ready'),**result})
                return result
            self.cancel.wait(.12)

    def preflight(self,node):
        for condition in node.metadata.get('preconditions',[]):
            result=self.await_visual(condition,node.id)
            if not result['matched']:
                raise NeedHelp('実行前の画面条件を確認できません: '+condition.get('label',condition.get('role','ready')))

    def _check_field_input(self,node,image,args):
        guard=node.metadata.get('field_input_guard')
        if not guard:return None
        from .field_evidence import locate,focused,rectangles
        from .field_roles import typed_value,physical_fields_match
        field=guard['field'];window=self.window_rect()
        rect=locate(image,window,self.grounder,field)
        if rect is None:raise NeedHelp('入力欄の役割と現在の位置を一意に確認できません。','field_unresolved')
        if node.primitive.value=='click_left':
            point=args.get('target');x,y,w,h=rect
            if not point or not (x<point[0]<x+w and y<point[1]<y+h):
                raise NeedHelp('選択位置が指定された入力欄の中にありません。','field_unresolved')
        if guard.get('require_focus'):
            style=guard.get('focus_style',field.get('focus_style'))
            focused_rects=[r for r in rectangles(image,window) if focused(image,r,style)]
            if len(focused_rects)!=1 or focused_rects[0]!=rect:
                raise NeedHelp('現在のフォーカスが指定された入力欄にあることを確認できません。','focus_unverified')
        if 'value' in field and node.primitive.value in ('key_chord','key_down','key_up'):
            from .business_values import request_values
            try:values=request_values(self.goal,labels=[field['label']])
            except ValueError as exc:raise NeedHelp(str(exc)) from exc
            if not physical_fields_match([field],values):
                raise NeedHelp('記録したキー列の欄・型・値が今回の依頼と一致しません。')
        if node.primitive.value=='type_text' and typed_value(args.get('text'),field['value_type']) is None:
            raise NeedHelp('入力する値が欄の型と一致しません。')
        return rect

    def _check_physical_value(self,node):
        field=node.metadata.get('physical_value_requirement')
        if not field:return
        from .field_roles import physical_fields_match
        from .business_values import request_values
        try:values=request_values(self.goal,labels=[field.get('label','')])
        except ValueError as exc:raise NeedHelp(str(exc)) from exc
        if not physical_fields_match([field],values):
            raise NeedHelp('物理入力の欄・型・値が今回の依頼と一致しません。過去値を流用しません。')

    def visit_limit(self,node):
        if 'max_visits' not in node.metadata: return self.max_visits
        limit=node.metadata['max_visits']
        if type(limit)!=int or not 1<=limit<=64: raise NeedHelp('ノード訪問上限は1〜64回です。')
        return limit

    def run(self,start_node_id,goal,variables=None,session_id='',context='',reset=True,route=None,reset_cancel=True):
        self.route_nodes = {n.id:n for n in route.nodes} if route else {}
        self.route_edges = {n.id:[] for n in route.nodes} if route else None
        if route:
            for edge in route.edges:self.route_edges[edge.source].append(edge)
            from .route_learning import RouteLearner,endpoint_context
            self.route_learner=RouteLearner(Path(self.store.path).with_suffix('.route-learning.sqlite3') if self.store.path!=':memory:' else ':memory:')
            self.route_learning_context=endpoint_context(route.completion,context)
        else:self.route_learner=None;self.route_learning_context=''
        self.traversed_edges=[]
        if reset:
            if reset_cancel:self.cancel.clear(); self.paused.clear()
            self._gesture_interrupted = False
            self._held_inputs.clear()
            self.visits.clear(); self.memory = WorkingMemory(); self.history = []
            self.last_edge = None
            self.screen_offset = [0,0]
            self.screen_transform = None
            self.restored_images = []
            self.postconditions_tainted = False
            self.gestures.clear()
        self.goal,self.context,self.session_id = goal,context,session_id
        for name,value in (variables or {}).items(): self.memory.set(name,value)
        node_id = start_node_id
        terminal = 'paused'
        failure_evidence={}
        all_matched = True
        try:
            for step in range(self.max_steps):
                self.check()
                revision = self.revision
                node = self.node(node_id)
                self.current = node_id
                if node is None: raise NeedHelp('ノードが見つかりません。')
                if node.metadata.get('hypothesis_only'):
                    raise NeedHelp('仮説検討用の経路は実行できません。現在画面から再確認してください。')
                if self.visits[node_id] >= self.visit_limit(node): raise NeedHelp('同じノードへの訪問回数上限に達しました。')
                self.visual_observation = None
                self.visual_focus=None
                before = self.capture()
                if node.metadata.get('verified_only'):
                    result=self.await_visual(node.expected['visual'],node.id)
                    if not result['matched']:raise NeedHelp('確認中に完了条件が変わりました。')
                    if 'subject_context_guard' in node.metadata:
                        # The completion and subject must be true in the same
                        # proof frame, not separately at different times.
                        from .skill_effects import check_context
                        guard=node.metadata['subject_context_guard']
                        from .subject_request import request_matches_context
                        if not request_matches_context(self.goal,guard):
                            raise NeedHelp('完了画面の対象を今回の依頼と対応付けられません。')
                        try:
                            with Image.open(result['image_path']) as source:
                                matched=isinstance(guard,dict) and check_context(
                                    guard,source.convert('RGB'),self.grounder,
                                    result.get('window_rect'),strict=True)
                        except InterruptedError:raise
                        except Exception as exc:
                            raise NeedHelp('完了画面の対象を確認できません: '+str(exc)) from exc
                        if not matched:raise NeedHelp('完了画面の本人・日付・項目を確認できません。')
                    self._emit('finished',{'state':'completed','steps':0,'goal_verified':True,'all_steps_verified':True,
                                           'image_path':result['image_path'],'reason':'already_complete'})
                    return 'completed'
                shortcuts=[e for e in self.outgoing(node_id) if e.stats.get('workflow_shortcut')]
                if node.primitive.value=='move' and not node.metadata.get('gesture_binding'):
                    eligible=[e for e in shortcuts if self.condition(e.condition)]
                    if eligible and self.route_learner:
                        options=[e for e in self.outgoing(node_id) if e.kind not in (EdgeKind.RETURN,EdgeKind.ERROR)]
                        priors=self.route_learner.probabilities(options,self.route_nodes,self.route_learning_context)
                        best=max(priors.values(),default=0.)
                        eligible=[e for e in eligible if priors.get(e.id,0.)>=best]
                    if len(eligible)==1:
                        edge=eligible[0]
                        self._emit('route_shortcut',{'source':node_id,'target':edge.target,'edge_id':edge.id,
                                                    'reason':'next_control_already_visible'})
                        node_id=edge.target;node=self.node(node_id);self.current=node_id;self.last_edge=edge.id
                        self.traversed_edges.append(edge);before=self.capture()
                if route and node_id!=route.nodes[-1].id and route.nodes[-1].metadata.get('inferred_grounding'):
                    from .conditions import check
                    terminal_node=route.nodes[-1]
                    anchor=terminal_node.metadata['inferred_grounding']
                    visible=check({'role':'ready','template':anchor['template'],'threshold':.94},before,self.grounder)
                    shortcut=next((e for e in self.outgoing(node_id) if e.stats.get('shortcut') and e.target==terminal_node.id),None)
                    if visible['matched'] and shortcut:
                        self._emit('route_shortcut',{'source':node_id,'target':terminal_node.id,'edge_id':shortcut.id,
                                   'reason':'goal_control_already_visible','source_observation_id':anchor['source_observation_id']})
                        node_id=terminal_node.id;node=terminal_node;self.current=node_id;self.last_edge=shortcut.id
                        self.traversed_edges.append(shortcut)
                context_guard=node.metadata.get('knowledge_context_guard') or {}
                predecessor=context_guard.get('predecessor_occurrence_id')
                if predecessor:
                    previous=self.node(self.history[-1]) if self.history else None
                    if previous is None or previous.metadata.get('knowledge_occurrence_id')!=predecessor:
                        raise NeedHelp('この操作に必要な直前の文脈を確認できないため、入力を止めました。','precondition_unverified')
                args = self.resolve(node,before)
                self.preflight(node)
                for preparation in range(3):
                    self.check()
                    pause_revision = self._pause_revision
                    before, args, approved = self._prepare_action(node, before, args)
                    self.check()
                    self._check_physical_value(node)
                    if node.metadata.get('field_input_guard') and 'subject_context_guard' not in node.metadata:
                        before=self.capture();current=self.resolve(node,before)
                        self._check_field_input(node,before,current)
                        if current!=args:
                            self._restore_presentation();args=current;continue
                        args=current
                    if 'subject_context_guard' in node.metadata:
                        # Approval and previews may take arbitrarily long. Use
                        # one fresh frame for both the subject check and the
                        # target coordinates; a previous preflight frame is not
                        # evidence of the current account, date, or row.
                        from .skill_effects import check_context
                        if not self._input_prepared and self.presentation is not None:
                            self._present('prepare_input',{'point':args.get('target',args.get('start'))})
                            self._input_prepared=True
                        before=self.capture()
                        guard=node.metadata['subject_context_guard']
                        from .subject_request import request_matches_context
                        if not request_matches_context(self.goal,guard):
                            raise NeedHelp('今回の依頼と操作対象の本人・日付・項目が一致しません。','subject_unverified')
                        try:
                            matched=isinstance(guard,dict) and check_context(
                                guard,before,self.grounder,self.window_rect(),strict=True)
                        except InterruptedError:
                            raise
                        except Exception as exc:
                            raise NeedHelp('操作対象を現在の画面で確認できません: '+str(exc)) from exc
                        if not matched:
                            raise NeedHelp('操作対象の本人・日付・項目を現在の画面で確認できません。','subject_unverified')
                        current=self.resolve(node,before)
                        fields=guard.get('subject_identity',{}).get('fields',[])
                        if fields:
                            primitive=node.primitive.value
                            if primitive in ('click_left','click_right','click_middle','double_click','mouse_down'):
                                from .subject_row import check_subject_row
                                row_fields=node.metadata.get('subject_row_fields',
                                    [f for f in fields if f['role']!='account'] if any(f['role']=='person' for f in fields) else fields)
                                if not all(check_subject_row(before,self.window_rect(),self.grounder,
                                        current.get('target'),field)['matched']
                                        for field in row_fields):
                                    raise NeedHelp('操作位置が指定された対象と日付の行にあることを確認できません。')
                            elif primitive in ('type_text','key_chord','key_down') and any(f['role'] in ('person','target') for f in fields):
                                from .subject_row import check_subject_row
                                rect=self._check_field_input(node,before,current)
                                if not rect or not all(check_subject_row(before,self.window_rect(),self.grounder,
                                        [rect[0]+rect[2]/2,rect[1]+rect[3]/2],f)['matched']
                                        for f in fields if f['role']!='account'):
                                    raise NeedHelp('入力先が対象の行にあることを確認できません。')
                        self._check_field_input(node,before,current)
                        self.check()
                        if current!=args:
                            # The subject is unchanged but the target moved
                            # after preview. Repeat preparation/approval for the
                            # actual point instead of authorizing a stale one.
                            self._restore_presentation()
                            args=current
                            continue
                        args=current
                    if revision != self.revision: raise NeedHelp('指示が更新されました。新しい目的で再開してください。')
                    from .skill_effects import subject_verification
                    self._emit('action_start',{'node_id':node_id,'label':node.label,'args':args,'approved':approved,
                                               'subject_verification':subject_verification(node.metadata.get('subject_context_guard')),
                                               'primitive':node.primitive.value,
                                               'step_id':self.current_step_id,'before_captured_at':before.info.get('r10_capture_completed_at'),
                                               'window_rect':self.window_rect(),
                                               'image_path':self.evidence(before)})
                    self.check()
                    if pause_revision == self._pause_revision:break
                    self._restore_presentation()
                    before=self.capture();args=self.resolve(node,before);self.preflight(node)
                else:raise NeedHelp('一時停止で操作の準備が繰り返し変わったため、入力を止めました。')
                started = time.perf_counter()
                input_started=time.monotonic()
                self.driver.execute(node.primitive,args,_InputPermit(self,pause_revision))
                self._emit('action_executed',{'node_id':node_id,'step_id':self.current_step_id,
                    'started_at':input_started,'ended_at':time.monotonic()})
                if node.primitive.value in ('key_down', 'mouse_down'):
                    self._held_inputs.add((node.primitive.value.split('_')[0], args.get('key', args.get('button'))))
                elif node.primitive.value in ('key_up', 'mouse_up'):
                    self._held_inputs.discard((node.primitive.value.split('_')[0], args.get('key', args.get('button'))))
                self.check()
                self._mark_changed_arguments(node,args)
                self.visits[node_id] += 1
                self.history.append(node_id)
                if not self._held_inputs:
                    self._restore_presentation()
                    self._emit('action_verifying',{'node_id':node_id,'label':node.label})
                result = self.verify(node,before)
                all_matched = all_matched and result['state']=='matched'
                result.update(node_id=node_id,label=node.label,latency_ms=(time.perf_counter()-started)*1000)
                result.update(step_id=self.current_step_id,step=len(self.history),primitive=node.primitive.value,args=args)
                self.memory.output(node_id,{'target':args.get('target'),'verified':result['state']=='matched'})
                self._emit('action_result',result)
                self._restore_presentation()
                self._present('record_step',result)
                if result['state']=='mismatch':
                    if self.last_edge: self.learn_result(self.last_edge,False,cause='environment',context=context_key(self.goal,self.context))
                    recovery=[e for e in self.outgoing(node_id) if e.kind==EdgeKind.ERROR]
                    if recovery:
                        edge=self.choose(recovery,self.capture())
                        if edge is not None:
                            self._emit('recovery',{'source':node_id,'target':edge.target,'edge_id':edge.id})
                            self.last_edge=edge.id; node_id=edge.target
                            continue
                    raise NeedHelp('観測した結果と画面が違います。誤選択とは断定せず、停止しました。','visual_mismatch')
                if self.last_edge and result['state']=='matched':
                    self.learn_result(self.last_edge,True,context=context_key(self.goal,self.context))
                edges = [e for e in self.outgoing(node_id) if e.kind not in (EdgeKind.RETURN,EdgeKind.ERROR)
                         and not e.stats.get('shortcut') and not e.stats.get('workflow_shortcut')]
                if not edges:
                    goal_verified=result['state']=='matched' and node.expected.get('visual',{}).get('role')=='completion'
                    terminal = 'completed' if all_matched or goal_verified else 'executed_ready' if result['state']=='ready' else 'executed_unverified'
                    if self.route_learner and goal_verified:
                        try:
                            learned=self.route_learner.record(self.session_id or str(time.monotonic_ns()),self.traversed_edges,
                                self.route_nodes,self.route_learning_context,True,'verified_goal',result,cancel=self.check)
                            self._emit('route_learning',{'success':True,'updated':learned,'edge_ids':[e.id for e in self.traversed_edges],
                                                        'evidence_image':result.get('image_path')})
                        except InterruptedError:raise
                        except Exception as learning_error:
                            self._emit('route_learning_error',{'message':str(learning_error),'updated':False,
                                                              'goal_verified':True})
                    self._emit('finished',{'state':terminal,'steps':step+1,'goal_verified':goal_verified,
                                           'all_steps_verified':all_matched})
                    return terminal
                edge = self.choose(edges,self.capture())
                if edge is None: raise NeedHelp('条件に合う遷移がないか、ループ上限に達しました。')
                self.last_edge = edge.id
                if self.route_learner:self.traversed_edges.append(edge)
                node_id = edge.target
            raise NeedHelp('操作数の上限に達しました。')
        except NextCandidate as exc:
            terminal='next_candidate';self._emit('memory_step_skipped',{'node_id':self.current,'message':str(exc)})
        except InterruptedError as exc:
            terminal = 'stopped'; self._emit('stopped',{'message':str(exc)})
        except NeedHelp as exc:
            terminal = 'paused';failure_evidence={'matched':False,'reason':str(exc)}
            try:failure_evidence['image_path']=self.evidence(self.capture())
            except Exception as capture_error:failure_evidence['capture_error']=str(capture_error)
            self._emit('need_help',{'message':str(exc),'node_id':self.current,'code':exc.code,**failure_evidence})
        except Exception as exc:
            terminal = 'error';failure_evidence={'matched':False,'reason':str(exc)}
            self._emit('error',{'message':str(exc),'node_id':self.current})
        finally:
            self.driver.release_all()
            self._held_inputs.clear()
            try:self._restore_presentation()
            except Exception as exc:self.emit('error', {'message': str(exc), 'node_id': self.current})
            if self.route_learner:
                try:
                    if terminal in ('paused','error') and self.traversed_edges:
                        try:self.route_learner.record(self.session_id or str(time.monotonic_ns()),[self.traversed_edges[-1]],
                            self.route_nodes,self.route_learning_context,False,'environment',failure_evidence,cancel=self.check)
                        except InterruptedError:pass
                        except Exception as learning_error:
                            self._emit('route_learning_error',{'message':str(learning_error),'updated':False,
                                                              'goal_verified':False})
                finally:self.route_learner.close();self.route_learner=None
        return terminal
