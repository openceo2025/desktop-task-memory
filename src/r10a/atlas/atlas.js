import {Space} from "./space.js";

const $ = id => document.getElementById(id);
const actions = {procedure:"手順",operation:"操作",skill:"技能",job:"仕事",claim:"仮説",concept:"概念"};
const roles = {completion:"完了画面",before:"操作前",target:"対象",after:"操作後"};
const mediaState = {
  not_recorded:"この画像は収録されていません。", unavailable:"保管先に画像が残っていません。",
  unverified:"この版と画像を結び付ける検証記録がありません。", invalid:"画像を読めないか、公開版と一致しません。"
};
const audioRelations = {during:"発話中の操作", described:"発話直前の操作", announced:"発話直後の操作"};
const axisNames = ["X · 横方向","Y · 奥行き","Z · 高さ"];
const emptyAxes = () => [[null,null],[null,null],[null,null]];
const state = {
  revision:null, catalog:null, source:new Map(), points:new Map(), axes:emptyAxes(), axisState:[], view:"space",
  selected:null, result:null, filtered:[], scope:"overview", anchor:null, offset:0, entry:0, step:0, role:null,
  neighbors:null, pages:1, missing:false, epoch:0, projectionEpoch:0, detailEpoch:0, closed:false
};

function elem(tag, content=null, className=null) {
  const element = document.createElement(tag);
  if (content !== null) element.textContent = String(content);
  if (className) element.className = className;
  return element;
}
function button(text, click, className=null) {
  const b=elem("button",text,className);b.type="button";b.addEventListener("click",click);return b;
}
function normalize(s) {return (s || "").normalize("NFKC").toLocaleLowerCase("ja");}
const formatNumber = n => new Intl.NumberFormat("ja-JP").format(n);
function readableDate(iso, time=false) {
  const d = new Date(iso);
  if (!iso || !Number.isFinite(d.getTime())) return "日時なし";
  return new Intl.DateTimeFormat("ja-JP",time ?
    {dateStyle:"medium",timeStyle:"short"} : {dateStyle:"medium"}).format(d);
}
function value(n) {return Number(n).toFixed(2);}
function timeTag(n) {return n ? n.toFixed(1) + "秒" : "";}
function label(id) {return id ? state.source.get(id)?.label || "この版にない記憶" : "";}

const map = new Space($("space"),id => select(id,{reveal:true}));
function notice(text="") {
  $("message").hidden=!text;
  $("message").textContent=text;
}
function clearMedia() {
  for(const media of $("detail").querySelectorAll("audio")) {media.pause();media.removeAttribute("src");media.load();}
}
function closed(message="ローカル閲覧を終了しました。このタブを閉じてください。") {
  if (state.closed) return;
  state.closed=true;state.epoch++;state.detailEpoch++;state.projectionEpoch++;
  clearMedia();$("detail").replaceChildren();$("selection").replaceChildren();$("cards").replaceChildren();
  state.source.clear();state.points.clear();state.result=null;state.catalog=null;state.filtered=[];state.neighbors=null;
  map.update({points:[],axes:[],axisStatus:[],depth:false,selected:null});
  $("main-workspace").hidden=true;$("atlas").ariaBusy=false;
  for (const id of ["refresh","close"]) $(id).disabled=true;
  if ($("anchor-dialog").open) $("anchor-dialog").close();
  notice(message);
}
function endpoint(path,options={}) {
  const params=new URLSearchParams(options);
  return "api/"+path+(params.size ? "?"+params:"");
}
async function request(path, options={}, payload=null) {
  const headers = payload ? {"Content-Type":"application/json"} : {};
  const response=await fetch(endpoint(path,options),{credentials:"omit",cache:"no-store",
    headers,method:payload?"POST":"GET",body:payload?JSON.stringify(payload):undefined});
  if(!response.ok) {
    const error=new Error("読み込みに失敗しました。");
    error.status=response.status;error.code=(await response.json().catch(()=>({}))).code;
    throw error;
  }
  return response.json();
}
function explain(error, container=null) {
  if (state.closed) return;
  if (error.status===423) return closed("記録・実行が始まったか、閲覧が終了しました。スクリーンショットを記録に入れないよう、このタブを閉じてください。");
  if (error.code==="revision_changed") {
    state.epoch++;state.projectionEpoch++;state.detailEpoch++;
    clearMedia();$("detail").replaceChildren();$("main-workspace").hidden=true;$("atlas").ariaBusy=false;
    notice("新しい整理結果が公開されました。版が混ざらないよう表示を止めました。「再読込」を押してください。");
    return;
  }
  const text=error.code==="data_busy" ? "整理用のデータに接続できません。少し待って再読込してください。"
      : error.code==="invalid_or_unverified" ? "対応したデータを確認できません。公開版や画像が一致しない場合は表示しません。"
      : "ローカルデータを読み込めません。R10で再度開くか、「再読込」を試してください。";
  if(container) container.replaceChildren(elem("p",text,"missing"));else notice(text);
}
function updateLens() {
  const hasIndex=Boolean(state.catalog?.indexed);
  $("lens").hidden=!hasIndex;
  $("space-view").disabled=!hasIndex;
  $("missing-only").disabled=!hasIndex;
  const preset = $("preset");
  preset.replaceChildren();
  for (const p of state.catalog?.presets || []) {const o=elem("option",p.label);o.value=p.id;preset.append(o);}
  const custom=elem("option","カスタム");custom.value="custom";preset.append(custom);preset.value=state.scope;
  $("focus-lens").disabled=!state.source.get(state.selected)?.indexed;
  const pick=$("axis-picker");pick.replaceChildren();
  const labels=state.axes.map(pair=>pair.map(label));
  for(let axis=0;axis<3;axis++){
    const group=elem("div",null,"axis");
    group.append(elem("strong",axisNames[axis]+(state.axisState[axis]==="flat"?"（差が小さい）":"")));
    for(let side=0;side<2;side++){
      const sign=side?"+":"−";
      const text=labels[axis][side] || "基準なし";
      const b=button(sign+" "+text,()=>pickAnchor(axis,side),state.axes[axis][side]?"":"unset");
      b.id="axis-"+axis+"-"+side;
      b.title=sign+" "+text;
      b.setAttribute("aria-label",axisNames[axis]+" "+sign+"の基準: "+text);
      group.append(b);
    }
    pick.append(group);
  }
  const active=labels.reduce((count,pair)=>count+Number(pair.some(Boolean)),0);
  $("lens-summary").textContent=hasIndex ? active+"本 · "+(labels[0].filter(Boolean).join(" ↔ ") || "基準なし") : "";
}
function legend() {
  const root=$("map-legend");root.replaceChildren();
  state.axes.forEach((pair,i)=>{
    if (!pair.some(Boolean) || (i===2 && !$("depth").checked)) return;
    const content=elem("span");
    content.append(elem("strong",["X","Y","Z"][i]+" "), elem("span",pair.map(label).map(s=>s||"基準なし").join(" ↔ ")));
    if(state.axisState[i]==="flat") content.append(elem("span","（差が小さい）"));
    root.append(content);
  });
}
function updateFilter({reset=false, fit=false}={}) {
  if (!state.catalog) return;
  if (reset) state.pages=1;
  const kind=$("kind").value, date=$("date").value, query=normalize($("search").value).trim().split(/\s+/).filter(Boolean);
  const oldest=Date.now()-Number(date)*86400000;
  state.filtered=state.catalog.cards.filter(card=>{
    if(kind!=="all" && (kind==="concept" ? ["procedure","operation"].includes(card.kind) : card.kind!==kind)) return false;
    if(state.missing && card.indexed) return false;
    if(date==="undated" && card.at) return false;
    if(date!=="all" && date!=="undated" && (!card.at || !(new Date(card.at).getTime()>=oldest))) return false;
    return !query.length || query.every(term=>card.search.includes(term));
  });
  const visible=state.filtered.map(card=>{
    const xyz=state.points.get(card.id);
    return xyz ? {id:card.id,kind:card.kind,label:card.label,x:xyz[0],y:xyz[1],z:xyz[2]} : null;
  }).filter(Boolean);
  map.update({points:visible,axes:state.axes.map(pair=>pair.map(label)),axisStatus:state.axisState,
              depth:$("depth").checked,selected:state.selected,fit});
  $("count").textContent=formatNumber(state.filtered.length)+"件";
  const missing=state.filtered.filter(card=>!card.indexed).length;
  $("coverage").textContent=(state.view==="space" ? "地図 "+formatNumber(visible.length)+"件 · " : "")+"投影なし "+formatNumber(missing)+"件";
  const noPoints=$("map-empty");
  const message=visible.length ? "" : state.filtered.length ? "この条件のカードは地図に出ません。カード表示で確認できます。" : "条件に合う記憶がありません。検索や種類を変更してください。";
  noPoints.textContent=message;noPoints.hidden=!message;
  if(state.view==="cards") renderCards();
  legend();
  renderNeighbors();
}
function renderCards() {
  const sort=$("sort").value, axis=["x","y","z"].indexOf(sort);
  const rows=[...state.filtered].sort((a,b)=>{
    if(axis>=0) {
      const x=state.points.get(a.id)?.[axis], y=state.points.get(b.id)?.[axis];
      if(x!==y) return x===undefined ? 1 : y===undefined ? -1 : x-y;
    }
    if(sort==="recent" && a.at!==b.at) return a.at < b.at ? 1 : -1;
    return a.label.localeCompare(b.label,"ja") || a.id.localeCompare(b.id);
  });
  const output=$("cards");output.replaceChildren();
  for(const item of rows.slice(0,state.pages*42)) {
    const b=button("",()=>select(item.id,{reveal:true}),"card");
    b.dataset.cardId=item.id;
    b.setAttribute("aria-pressed", item.id===state.selected);
    b.append(elem("small",(actions[item.kind] || "記憶")+" · "+readableDate(item.at)),elem("strong",item.label));
    if(item.subject || item.effect) b.append(elem("small",item.subject || item.effect));
    const coords=state.points.get(item.id);
    if(coords) coords.forEach((number,i)=>{
      if(!state.axes[i].some(Boolean) || (i===2 && !$("depth").checked)) return;
      const meter=elem("meter");meter.min=-1;meter.max=1;meter.value=number;
      meter.setAttribute("aria-label",axisNames[i]+" "+value(number));
      const row=elem("span",null,"metric");row.append(elem("span",["X","Y","Z"][i]),meter,elem("span",value(number)));b.append(row);
    });
    else b.append(elem("span","投影なし","missing"));
    output.append(b);
  }
  if (!rows.length) output.append(elem("p","条件に合う記憶がありません。","muted"));
  $("more").hidden=rows.length<=state.pages*42;
}
function setView(next) {
  state.view=next;
  $("space-panel").hidden=next!=="space";$("card-panel").hidden=next!=="cards";
  $("space-view").setAttribute("aria-pressed",next==="space");
  $("card-view").setAttribute("aria-pressed",next==="cards");
  updateFilter();
}
async function projection(fit=true) {
  if (!state.catalog?.indexed) return;
  const token=++state.projectionEpoch;
  try {
    $("map-type-label").textContent="配置を更新中…";
    const response=await request("projection",{},{revision:state.revision,axes:state.axes});
    if(token!==state.projectionEpoch || state.closed) return;
    state.points=new Map(response.points.map(([id,...rest])=>[id,rest]));
    state.axisState=response.axis_state;
    $("map-type-label").textContent="意味のスペース";
    updateLens();updateFilter({fit});
  } catch(error) {
    if(token===state.projectionEpoch) {
      $("map-type-label").textContent="配置を表示できません";
      state.points.clear();updateFilter();explain(error);
    }
  }
}
function setAxes(axes, scope="custom") {
  state.scope=scope;state.axes=axes.map(pair=>[...pair]);state.axisState=[];
  updateLens();return projection();
}
function pickAnchor(axis, side) {
  state.anchor=[axis,side];
  $("anchor-title").textContent=axisNames[axis]+" · "+(side===0?"−":"＋")+"側の基準";
  $("anchor-search").value="";
  updateAnchorResults();
  $("anchor-dialog").showModal();$("anchor-search").focus();
}
function setAnchor(id) {
  const [axis,side]=state.anchor;
  const updated=state.axes.map(pair=>[...pair]);
  if(id && updated[axis][1-side]===id) updated[axis][1-side]=null;
  updated[axis][side]=id;
  $("anchor-dialog").close();
  setAxes(updated);
  $("axis-"+axis+"-"+side).focus();
}
function updateAnchorResults() {
  if(!state.anchor) return;
  const [axis,side]=state.anchor;
  const needle=normalize($("anchor-search").value).trim();
  const root=$("anchor-results");root.replaceChildren();
  const current=state.axes[axis][side];
  const rows=[...state.source.values()].filter(c=>c.indexed && (!needle || c.search.includes(needle)));
  const rank=c=>c.id===current?-2:c.id===state.selected?-1:c.kind==="procedure"?0:1;
  rows.sort((a,b)=>rank(a)-rank(b)||a.label.localeCompare(b.label,"ja"));
  for(const c of rows.slice(0,18)) {
    const b=button(c.label+" · "+(actions[c.kind]||"記憶"),()=>setAnchor(c.id));
    b.dataset.anchorId=c.id;
    b.setAttribute("aria-pressed", c.id===current);
    root.append(b);
  }
  if(!rows.length) root.append(elem("p","基準にできる記憶が見つかりません。","muted"));
  else if(rows.length>18) root.append(elem("p","先頭18件。検索で絞り込めます。","muted"));
}
function focusLens() {
  if(!state.source.get(state.selected)?.indexed) return;
  const other=state.axes.filter(pair=>pair.some(Boolean) && !pair.includes(state.selected));
  const base=other.concat([[null,null],[null,null]]);
  setAxes([[null,state.selected],base[0],base[1]]);
}
function select(id,{reveal=false}={}) {
  if(!state.source.has(id)) return;
  if(reveal && matchMedia("(max-width:790px)").matches) $("selection").scrollIntoView({block:"start"});
  if(state.selected===id && state.result) {
    map.select(id);return;
  }
  state.selected=id;state.result=null;state.neighbors=null;state.entry=0;state.offset=0;state.step=0;state.role=null;
  map.select(id);$("focus-lens").disabled=!state.source.get(id)?.indexed;
  if(state.view==="cards") {
    for(const b of $("cards").querySelectorAll("[data-card-id]")) b.setAttribute("aria-pressed",b.dataset.cardId===id);
  }
  showSelection();
  loadDetail({withNeighbors:true});
}
function showSelection() {
  const card=state.source.get(state.selected), target=$("selection");target.replaceChildren();
  if(!card) {
    target.append(elem("h2","記憶を選ぶ"),elem("p","地図の点またはカードから、画面・音声・操作の証拠を確認できます。"));
    return;
  }
  target.append(elem("span",(actions[card.kind]||"記憶")+" / "+readableDate(card.at),"eyebrow"), elem("h2",card.label));
  if(card.subject) target.append(elem("p",card.subject));
  target.append(elem("span",card.indexed?"768次元索引あり":"投影なし",card.indexed?"measure":"missing"));
  if(card.steps) target.append(elem("span",card.steps+" 操作","badge"));
  if(card.speech_pending) target.append(elem("span","声の説明は未整理","missing"));
  if(card.indexed) {
    const onMap=button("地図で位置を見る",()=>{
      if(!state.filtered.some(c=>c.id===card.id)){state.missing=false;$("missing-only").setAttribute("aria-pressed","false");$("kind").value="all";$("date").value="all";$("search").value="";}
      setView("space");map.center(card.id);
    },"small");
    target.append(onMap);
  }
}
async function loadDetail({withNeighbors=false}={}) {
  clearMedia();
  const target=$("detail");
  if(!state.selected) {target.replaceChildren();return;}
  const id=state.selected, generation=++state.detailEpoch;
  const query={r:state.revision,id,entry:state.entry,offset:state.offset};
  target.replaceChildren(elem("p","証拠を確認しています…","muted"));
  if(withNeighbors) {
    request("neighbors",{r:state.revision,id}).then(data=>{
      if(state.selected===id && state.revision===query.r && !state.closed){state.neighbors=data;renderNeighbors();}
    }).catch(error=>{if(state.selected===id && error.status===409)explain(error);});
  }
  try {
    const result=await request("detail",query);
    if(generation!==state.detailEpoch || state.closed) return;
    state.result=result;
    state.step=result.steps.find(item=>!item.missing)?.n ?? 0;
    state.role=null;
    renderDetail();renderNeighbors();
  }catch(error){if(generation===state.detailEpoch)explain(error,target);}
}
function section(title) {
  const block=elem("section",null,"detail-block");block.append(elem("h3",title));return block;
}
function mediaControls(record, current, target) {
  const choices={...(record.card.kind==="procedure"?{completion:record.completion}:{}),...(current?.images || {})};
  if(!Object.keys(choices).length)return;
  if(!state.role || !choices[state.role]) {
    state.role=Object.keys(choices).find(role=>choices[role]==="available") || Object.keys(choices)[0];
  }
  const images=section("画面の証拠");
  const roleName=role=>role==="completion" && record.completion_kind==="crop" ? "完了の目印" : roles[role];
  const group=elem("div",null,"media-bar");
  if(current && state.role!=="completion") group.append(elem("span","操作 "+(current.n+1),"badge"));
  for(const [role,status] of Object.entries(choices)){
    const b=button(roleName(role)+(status==="available"?"":" · なし"),()=>{state.role=role;renderDetail();},"small");
    b.setAttribute("aria-pressed",state.role===role);b.dataset.role=role;group.append(b);
  }
  images.append(group);
  const box=elem("div",null,"media");
  if(choices[state.role]==="available"){
    const image=elem("img");
    image.alt=(roleName(state.role)||"画面")+"の保存画像";
    image.src=endpoint("image",{id:state.selected,r:state.revision,entry:state.entry,step:state.step,role:state.role});
    image.addEventListener("error",()=>box.replaceChildren(elem("p",mediaState.invalid)));
    box.append(image);
  } else box.append(elem("p",mediaState[choices[state.role]]||mediaState.not_recorded));
  images.append(box);target.append(images);
}
function audioDetail(step, target) {
  if(!step || step.missing)return;
  const block=section("音声");
  if(!step.audio.length) block.append(elem("p","この操作と結び付く原音の記録はありません。"));
  for(const clip of step.audio){
    const row=elem("div",null,"clip");
    row.append(elem("span",audioRelations[clip.relation]||"記録上の前後関係","badge"),
               elem("span",readableDate(clip.at,true)+" "+timeTag(clip.seconds),"muted"));
    if(clip.transcript)row.append(elem("p",clip.transcript));else row.append(elem("p","確認できる書き起こしはありません。"));
    if(clip.available) row.append(button("保存した原音を再生",event=>{
      for(const playing of target.querySelectorAll("audio")) playing.pause();
      const player=elem("audio");
      player.controls=true;player.preload="none";
      player.src=endpoint("audio",{r:state.revision,id:state.selected,entry:state.entry,step:state.step,clip:clip.id});
      player.addEventListener("error",()=>player.replaceWith(elem("p","原音は読み込めません。")));
      event.currentTarget.replaceWith(player);player.play().catch(()=>{});
    },"small"));
    else row.append(elem("p","原音ファイルが保管先にありません。"));
    block.append(row);
  }
  target.append(block);
}
function renderDetail() {
  clearMedia();
  const target=$("detail"), record=state.result;target.replaceChildren();
  if(!record)return;
  const current=record.steps.find(step=>step.n===state.step);
  mediaControls(record,current,target);
  if(record.purpose || record.effects?.length) {
    const block=section("記録の説明");
    if(record.purpose)block.append(elem("p",record.purpose));
    if(record.effects?.length)block.append(elem("p",record.effects.join(" / ")));
    target.append(block);
  }
  if(record.entry_count) {
    const block=section("操作の順番");
    if(record.entry_count>1){
      const entry=elem("div",null,"entry-nav"), title=elem("label","収録回 ");
      const picker=elem("select");picker.setAttribute("aria-label","収録回");
      for(let i=0;i<record.entry_count;i++){const o=elem("option",(i+1)+"回目");o.value=i;picker.append(o);}
      picker.value=state.entry;
      picker.addEventListener("change",()=>{state.entry=Number(picker.value);state.offset=0;loadDetail();});
      title.append(picker);entry.append(title);block.append(entry);
    }
    const list=elem("ol",null,"steps");
    for(const item of record.steps){
      const li=elem("li"), b=button("",()=>{
        state.step=item.n;state.role=null;
        // Move to the selected operation's image, not back to final result.
        if(item.images?.before==="available")state.role="before";
        else state.role=Object.keys(item.images || {}).find(role=>item.images[role]==="available") || "before";
        renderDetail();$("detail").querySelector("[data-step='"+item.n+"']")?.focus({preventScroll:true});
      },"step");
      b.dataset.step=item.n;
      b.disabled=!!item.missing;
      b.setAttribute("aria-pressed",item.n===state.step && !item.missing);
      const text=item.missing?"操作の証拠が見つかりません":item.action+(item.label&&item.label!==item.action?" · "+item.label:"");
      b.append(elem("span",String(item.n+1).padStart(2,"0"),"step-num"),elem("span",text),
               elem("span",item.audio?.length?"音声あり": item.approval?"要承認":"","step-meta"));
      if(item.target) b.title=item.target;
      li.append(b);list.append(li);
    }
    if(!record.steps.length)list.append(elem("li","公開版に操作の証拠がありません。","muted"));
    block.append(list);
    if(record.next_offset!==null || state.offset){
      const pages=elem("div",null,"step-nav");
      const prev=button("前の操作",()=>{state.offset=Math.max(0,state.offset-24);loadDetail();});
      const next=button("次の操作",()=>{state.offset=record.next_offset;loadDetail();});
      prev.disabled=!state.offset;next.disabled=record.next_offset===null;
      pages.append(prev,elem("span",(state.offset+1)+"–"+(state.offset+record.steps.length)+" / "+record.total_steps,"badge"),next);
      block.append(pages);
    }
    if(current && !current.missing) {
      const line=[readableDate(current.at,true),current.target].filter(Boolean).join(" · ");
      block.append(elem("p",line));
    }
    target.append(block);
  }
  audioDetail(current,target);
  if(record.related?.length){
    const related=section("参照する手順");
    for(const id of record.related) related.append(button(label(id),()=>select(id),"small"));
    target.append(related);
  }
  if(record.card.basis){
    const basis=elem("details",null,"detail-block");
    basis.append(elem("summary","位置に使った索引テキスト"),elem("p",record.card.basis));
    if(record.card.representations>1)basis.append(elem("p",record.card.representations+"表現のうち代表の1つを表示しています。"));
    target.append(basis);
  }
}
function renderNeighbors(){
  const global=$("global-neighbors"), visual=$("map-neighbors");
  global.replaceChildren();visual.replaceChildren();
  global.append(elem("h3","768次元で近い"),elem("p","保存済みベクトルのコサイン類似度。実行成功率ではありません。"));
  if (!state.neighbors?.neighbors?.length)global.append(elem("p",state.source.get(state.selected)?.indexed?"比較できる近傍はありません。":"この記憶には照合できるベクトルがありません。"));
  for(const row of state.neighbors?.neighbors || []){
    const b=button("",()=>select(row.id),"neighbor");
    b.append(elem("span",label(row.id)),elem("b",value(row.cosine)));global.append(b);
  }
  visual.append(elem("h3","この地図で近い"),elem("p","今の軸だけでの距離。フィルター中の点のみです。"));
  const p=state.points.get(state.selected);
  if(!p || !state.axisState.some((item,i)=>item==="ok" && (i!==2 || $("depth").checked))){
    visual.append(elem("p","この条件では地図上の近さを比較できません。"));return;
  }
  const dims=$("depth").checked?3:2;
  const candidates=state.filtered.filter(c=>c.id!==state.selected && state.points.has(c.id)).map(c=>{
    const q=state.points.get(c.id);
    return {id:c.id,d:Math.hypot(...q.slice(0,dims).map((v,i)=>v-p[i]))};
  }).sort((a,b)=>a.d-b.d || a.id.localeCompare(b.id)).slice(0,5);
  for(const row of candidates){
    const b=button("",()=>select(row.id),"neighbor");
    b.append(elem("span",label(row.id)),elem("b",value(row.d)));visual.append(b);
  }
  if(!candidates.length)visual.append(elem("p","このフィルターに他の点はありません。"));
}
async function initialize({refreshed=false}={}) {
  const epoch=++state.epoch;
  state.projectionEpoch++;state.detailEpoch++;
  $("atlas").ariaBusy=true;$("main-workspace").hidden=true;
  clearMedia();
  notice("公開した記憶を確認しています…");
  try{
    const data=await request("catalog");
    if(epoch!==state.epoch || state.closed)return;
    const previous=state.revision, chosen=state.selected;
    state.revision=data.revision;state.catalog=data;
    state.source=new Map(data.cards.map(card=>{
      card.search=normalize([card.label,card.subject,card.effect,actions[card.kind]].filter(Boolean).join(" "));
      return [card.id,card];
    }));
    state.points.clear();state.neighbors=null;state.selected=null;state.result=null;
    $("detail").replaceChildren();$("selection").replaceChildren();
    $("atlas").ariaBusy=false;
    if(data.state==="empty"){
      notice("整理した記憶はまだありません。R10の「整理」から索引付きで整理すると、ここに表示されます。");
      return;
    }
    if(!data.cards.length) notice("この公開版には表示できる記憶がありません。次の整理後に再読込してください。");
    else if(data.state==="invalid_index") notice("この版の索引を検証できません。地図は表示せず、保存されたカードだけを表示します。");
    else if(!data.indexed) notice("この公開版に検証済みの768次元索引はありません。カードと証拠は表示できます。");
    else notice();
    const edition=$("edition");edition.replaceChildren();
    const revision=elem("span","版 "+(data.revision || "").slice(-9));
    revision.title=data.revision || "";
    edition.append(elem("strong",data.indexed?formatNumber(data.indexed)+"件の索引":"公開済みカード"),elem("br"),revision);
    if(!data.counts.procedure && $("kind").value==="procedure")$("kind").value="all";
    const preserved=refreshed && previous===data.revision && state.axes.every(a=>a.every(id=>!id||state.source.get(id)?.indexed));
    const preset=data.presets[0];
    if(!preserved){state.axes=(preset?.axes || emptyAxes()).map(p=>[...p]);state.scope=preset?.id || "custom";}
    state.axisState=[];state.missing=false;$("missing-only").setAttribute("aria-pressed","false");
    if(!data.indexed)state.view="cards";
    $("main-workspace").hidden=false;
    setView(state.view);updateLens();showSelection();
    if(data.indexed) await projection();
    if(epoch!==state.epoch || state.closed)return;
    const first=state.filtered.find(c=>c.id===chosen) || [...state.filtered].sort((a,b)=>
      (Number(b.indexed)-Number(a.indexed)) || b.at.localeCompare(a.at) || a.label.localeCompare(b.label,"ja"))[0];
    if(first)select(first.id);
  }catch(error){
    if(epoch===state.epoch){$("atlas").ariaBusy=false;explain(error);}
  }
}

$("space-view").addEventListener("click",()=>{state.missing=false;$("missing-only").setAttribute("aria-pressed","false");setView("space");});
$("card-view").addEventListener("click",()=>setView("cards"));
$("back-to-explorer").addEventListener("click",()=>{ $("search").focus(); });
for(const event of ["input","search"]) $("search").addEventListener(event,()=>updateFilter({reset:true}));
for(const id of ["kind","date","sort","depth"]) $(id).addEventListener("change",()=>updateFilter({reset:true}));
$("refresh").addEventListener("click",()=>initialize({refreshed:true}));
$("preset").addEventListener("change",()=>{
  const p=state.catalog?.presets.find(preset=>preset.id===$("preset").value);
  if(p)setAxes(p.axes,p.id);
});
$("swap-lens").addEventListener("click",()=>setAxes([state.axes[1],state.axes[0],state.axes[2]]));
$("focus-lens").addEventListener("click",focusLens);
$("zoom-in").addEventListener("click",()=>map.zoom(1.25));
$("zoom-out").addEventListener("click",()=>map.zoom(.8));
$("fit").addEventListener("click",()=>map.fit());
$("more").addEventListener("click",()=>{state.pages++;renderCards();});
$("missing-only").addEventListener("click",()=>{
  state.missing=!state.missing;state.pages=1;
  $("missing-only").setAttribute("aria-pressed",state.missing);
  if(state.missing)setView("cards");else updateFilter({reset:true});
});
$("anchor-search").addEventListener("input",updateAnchorResults);
$("anchor-close").addEventListener("click",()=>$("anchor-dialog").close());
$("anchor-clear").addEventListener("click",()=>setAnchor(null));
$("close").addEventListener("click",async()=>{
  try{await request("close",{},{action:"close"});}catch{}
  closed();
});
let missed=0;
setInterval(async()=>{
  if(state.closed)return;
  try{await request("status");missed=0;}
  catch(error){
    if(error.status===423)explain(error);
    else if(++missed>=2)closed("R10の閲覧用接続が終了しました。このタブを閉じてください。");
  }
},3000);
initialize();
