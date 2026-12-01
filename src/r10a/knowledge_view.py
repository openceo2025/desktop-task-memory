"""Read-only knowledge provenance browser; never generates or executes inputs."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk


from .brand import APP_NAME


class KnowledgeWindow:
    def __init__(self,root,load_revision,show_evidence):
        self.window=tk.Toplevel(root)
        self.window.title(f'{APP_NAME} · 整理した知識と元の記録')
        self.window.geometry('920x660')
        self.load_revision,self.show_evidence=load_revision,show_evidence
        self.items={};self.document={};self.revision_ids=[]
        header=ttk.Frame(self.window,padding=12);header.pack(fill='x')
        ttk.Label(header,text='保存した知識の版').pack(side='left')
        self.version=ttk.Combobox(header,state='readonly',width=70)
        self.version.pack(side='left',padx=10)
        self.version.bind('<<ComboboxSelected>>',lambda event:self.load_revision(self.revision_ids[self.version.current()]))
        self.summary=ttk.Label(self.window,wraplength=880,padding=12)
        self.summary.pack(fill='x')
        body=ttk.Frame(self.window,padding=12);body.pack(fill='both',expand=True)
        self.tree=ttk.Treeview(body,show='tree',selectmode='browse',height=10)
        self.tree.column('#0',width=390)
        scroll=ttk.Scrollbar(body,orient='vertical',command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side='left',fill='both',expand=True);scroll.pack(side='left',fill='y')
        self.details=tk.Text(body,width=48,wrap='word',padx=12,pady=12,state='disabled')
        self.details.pack(side='left',fill='both',expand=True,padx=(12,0))
        self.tree.bind('<<TreeviewSelect>>',self._selected)
        footer=ttk.Frame(self.window,padding=12);footer.pack(fill='x')
        self.before=ttk.Button(footer,text='元の操作前画像を見る',command=lambda:self._image(False),state='disabled')
        self.after=ttk.Button(footer,text='元の結果画像を見る',command=lambda:self._image(True),state='disabled')
        self.before.pack(side='left');self.after.pack(side='left',padx=8)
        ttk.Label(footer,text='閲覧している版への切替・PC操作は行いません。').pack(side='right')

    def show(self,payload):
        self.document=payload.get('document') or {}
        active=payload.get('active_revision');revision=self.document.get('revision_id')
        self.revision_ids=[r['revision_id'] for r in reversed(payload.get('revisions',[]))]
        self.version['values']=[('使用中 · ' if r['revision_id']==active else '')+r['created_at'][:19]+' · '+r['revision_id'][-12:]
                               for r in reversed(payload.get('revisions',[]))]
        if revision in self.revision_ids:self.version.current(self.revision_ids.index(revision))
        report=self.document.get('report',{});counts=report.get('counts',{})
        self.summary.configure(text=('まだ整理した知識がありません。記録後、操作のない間に自動で整理します。' if not revision else
            f"{counts.get('procedures',0)}手順 · {counts.get('families',0)}種類の操作 · {counts.get('slots',0)}入力変数 · "
            f"画像の検証待ち {report.get('holdout',{}).get('deferred',0)}件\n"
            '手順を開いて操作を選ぶと、根拠となった元の画像を確認できます。記録した結果は、再実行の成功実績とは別です。'))
        children=self.tree.get_children()
        if children:self.tree.delete(*children)
        self.items={}
        occurrences={o['id']:o for o in self.document.get('occurrences',[])}
        for table,label in (('abstractions','技能・仕事'),('claims','意味の仮説'),('physical_fields','物理入力の欄'),
                            ('execution_hypotheses','実行から見直した仮説')):
            rows=self.document.get(table,[])
            if rows:
                group=self.tree.insert('','end',text=f'{label} · {len(rows)}件')
                self.items[group]=('semantic',{'description':label,'count':len(rows)})
                for item in rows:
                    title=item.get('description') or item.get('text') or item.get('value','')
                    if table=='execution_hypotheses':title={'supported':'支持','unresolved':'未解決','contradicted':'反例'}[item['status']]+' · '+title
                    iid=self.tree.insert(group,'end',text=title)
                    self.items[iid]=('review' if table=='execution_hypotheses' else 'semantic',item)
        for procedure in self.document.get('procedures',[]):
            task=procedure['task'];pid=self.tree.insert('','end',text=task.get('label','手順'))
            self.items[pid]=('procedure',procedure)
            for index,entry in enumerate(procedure.get('entries',[])):
                parent=self.tree.insert(pid,'end',text=f"開始候補 {index+1} · {len(entry['occurrence_ids'])}操作")
                self.items[parent]=('entry',entry)
                for position,ref in enumerate(entry['occurrence_ids']):
                    occurrence=occurrences[ref];node=occurrence['node']
                    iid=self.tree.insert(parent,'end',text=f"{position+1}. {node.get('label') or node['primitive']}")
                    self.items[iid]=('occurrence',occurrence)
        self._text(report.get('variable_coverage',{}).get('reason','手順または操作を選択してください。'))
        self.before.configure(state='disabled');self.after.configure(state='disabled')
        self.window.deiconify();self.window.lift()

    def _text(self,text):
        self.details.configure(state='normal');self.details.delete('1.0','end')
        self.details.insert('1.0',text);self.details.configure(state='disabled')

    def _selected(self,event=None):
        selected=self.tree.selection()
        if not selected:return
        kind,item=self.items[selected[0]]
        self.before.configure(state='disabled');self.after.configure(state='disabled')
        if kind=='review':
            evidence=[e for e in self.document.get('execution_evidence',[]) if e['id'] in item['evidence_ids']]
            text=json.dumps({**item,'evidence':evidence},ensure_ascii=False,indent=2)
            self.before.configure(state='normal' if any(e.get('start') or e.get('before') for e in evidence) else 'disabled')
            self.after.configure(state='normal' if any(e.get('result') for e in evidence) else 'disabled')
        elif kind=='semantic':
            text=json.dumps(item,ensure_ascii=False,indent=2)
        elif kind=='procedure':
            task=item['task']
            text=task.get('label','手順')+'\n\n記録した結果\n'+'\n'.join(task.get('effects',[]))
            text+='\n\n元の観測: '+str(len(item.get('source_observation_ids',[])))+'件'
        elif kind=='entry':
            text='現在の画面に合えば、この候補の途中から実行できます。\n\n操作順と繰り返しは元の観測を保持しています。'
        else:
            obs=item['observation'];node=item['node']
            examples=[e for e in self.document.get('exemplars',[]) if e['source_observation_id']==item['source_observation_id']]
            text=(node.get('label') or node['primitive'])+'\n\n記録日時: '+obs.get('created_at','不明')
            text+='\n入力: '+json.dumps({k:v['value'] for k,v in node['args'].items()},ensure_ascii=False)
            text+='\n入力方法: '+obs.get('raw_event',{}).get('input_method','不明')
            text+='\n\n画像: '+('代表として使用' if any(e['state']=='active' for e in examples) else '予備として保持')
            text+='\n元の観測: '+item['source_observation_id']
            slots=[s for s in self.document.get('slots',[]) if s['id'] in item.get('slot_ids',[])]
            for slot in slots:
                text+='\n\n変数: '+slot['label']+'\n観察した値: '+', '.join(slot['observed_values'])
            self.before.configure(state='normal' if obs.get('screenshot_path') else 'disabled')
            self.after.configure(state='normal' if obs.get('raw_event',{}).get('outcomes') else 'disabled')
        self._text(text)

    def _image(self,after):
        selected=self.tree.selection()
        if not selected:return
        kind,item=self.items[selected[0]]
        if kind=='review':
            evidence=[e for e in self.document.get('execution_evidence',[]) if e['id'] in item['evidence_ids']]
            proofs=[e.get('result') if after else e.get('start') or e.get('before') for e in evidence]
            proof=next((p for p in proofs if p),None)
            if proof:
                self.show_evidence({'image_path':proof['image_path'],'label':item['text'],'kind':'local_execution'},
                                   item['id']+('-after' if after else '-before'))
                self.window.withdraw()
            return
        if kind!='occurrence':return
        obs=item['observation'];path=obs.get('screenshot_path')
        if after:path=(obs.get('raw_event',{}).get('outcomes') or [{}])[-1].get('screenshot_path')
        if path:
            self.show_evidence({'node_id':item['source_node_id'],'image_path':path,
                'label':item['node'].get('label'),'kind':'observed'},item['id']+('-after' if after else '-before'))
            self.window.withdraw()
