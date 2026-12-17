/* Fixed-camera, pan/zoom atlas. No hidden rotation or fabricated coordinates. */
const tones = {procedure:"#80ebcf", operation:"#85bbff", skill:"#eac39a", job:"#f7d77d", claim:"#c4aaff", concept:"#c4aaff"};
const plane = ["#89baf0", "#9da7e1", "#d8ae7f"];
const clip = (value, low, high) => Math.max(low, Math.min(high, value));

export class Space {
  constructor(canvas, onSelect) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSelect = onSelect;
    this.points = [];
    this.hits = [];
    this.axes = [];
    this.axisStatus = [];
    this.view = {x:0,y:0,z:1};
    this.depth = true;
    this.selected = null;
    this.domain = .25;
    this.size = {w:1,h:1};
    this.drag = null;
    this.frame = 0;
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      canvas.focus({preventScroll:true});
      this.drag = {id:event.pointerId, x:event.clientX, y:event.clientY, vx:this.view.x, vy:this.view.y, moved:false};
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      const drag = this.drag;
      if (!drag || drag.id !== event.pointerId) return;
      const dx = event.clientX-drag.x, dy = event.clientY-drag.y;
      if (!drag.moved && Math.hypot(dx,dy) < 4) return;
      drag.moved = true;
      canvas.classList.add("dragging");
      this.view.x = drag.vx+dx;
      this.view.y = drag.vy+dy;
      this.schedule();
    });
    const finish = event => {
      const drag = this.drag;
      if (!drag || drag.id !== event.pointerId) return;
      this.drag = null;
      canvas.classList.remove("dragging");
      if (!drag.moved && event.type === "pointerup") this.pick(event);
    };
    canvas.addEventListener("pointerup", finish);
    canvas.addEventListener("pointercancel", finish);
    canvas.addEventListener("lostpointercapture", finish);
    canvas.addEventListener("wheel", event => {
      // Zoom the map without trapping ordinary page scrolling on touchpads.
      if (!event.ctrlKey && !event.shiftKey) return;
      event.preventDefault();
      const bounds = canvas.getBoundingClientRect();
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : 1);
      this.zoom(Math.exp(-delta*.003), event.clientX - bounds.left, event.clientY - bounds.top);
    }, {passive:false});
    canvas.addEventListener("keydown", event => {
      if (event.key === "+" || event.key === "=") this.zoom(1.24);
      else if (event.key === "-") this.zoom(1/1.24);
      else if (event.key === "Home") this.fit();
      else if (event.key.startsWith("Arrow")) {
        const step = 36;
        this.view.x += event.key === "ArrowLeft" ? step : event.key === "ArrowRight" ? -step : 0;
        this.view.y += event.key === "ArrowUp" ? step : event.key === "ArrowDown" ? -step : 0;
        this.schedule();
      } else return;
      event.preventDefault();
    });
    this.resize = new ResizeObserver(() => this.schedule());
    this.resize.observe(canvas);
  }

  update({points, axes, axisStatus, depth, selected, fit=false}) {
    this.points = points;
    this.axes = axes;
    this.axisStatus = axisStatus;
    this.depth = depth;
    this.selected = selected;
    if (fit) {
      this.domain = points.reduce((max,p) => Math.max(max,Math.abs(p.x),Math.abs(p.y),depth ? Math.abs(p.z) : 0),.18);
      this.fit();
    } else this.schedule();
  }
  select(id) { this.selected = id; this.schedule(); }

  zoom(change, x=this.size.w*.5, y=this.size.h*.54) {
    const before = this.view.z;
    this.view.z = clip(before*change,.36,14);
    const f = this.view.z/before;
    this.view.x = x-this.size.w*.50 - (x-this.size.w*.50-this.view.x)*f;
    this.view.y = y-this.size.h*.54 - (y-this.size.h*.54-this.view.y)*f;
    this.schedule();
  }
  fit() {
    this.view = {x:0,y:0,z:1};
    this.schedule();
  }

  coordinates(x,y,z=0) {
    const {w,h} = this.size;
    const factor = Math.min(w*.34,h*.45)*this.view.z/this.domain;
    return [w*.50 + this.view.x + factor*(x-.36*y),
            h*.54 + this.view.y - factor*(.58*y+.68*(this.depth ? z : 0))];
  }
  center(id) {
    const point = this.points.find(item => item.id===id);
    if (!point) return;
    const [x,y] = this.coordinates(point.x, point.y, point.z);
    this.view.x += this.size.w*.5-x;
    this.view.y += this.size.h*.54-y;
    this.schedule();
  }

  pick(event) {
    const bounds = this.canvas.getBoundingClientRect();
    const x = event.clientX-bounds.left, y = event.clientY-bounds.top;
    const close = this.hits.map(hit => ({...hit, d:Math.hypot(x-hit.x,y-hit.y)}))
      .filter(hit => hit.d <= 12).sort((a,b)=>a.d-b.d || (a.id < b.id ? -1 : 1));
    if (!close.length) return;
    const nearest = close.filter(hit => hit.d <= close[0].d+3);
    const current = nearest.findIndex(hit=>hit.id===this.selected);
    this.onSelect(nearest[(current+1) % nearest.length].id);
  }

  schedule() {
    if (!this.frame) this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  line(start,end,stroke,width=1) {
    const c=this.ctx;
    c.beginPath();
    c.moveTo(...start);c.lineTo(...end);c.lineWidth=width;c.strokeStyle=stroke;c.stroke();
  }

  label(text,x,y,color,limit,background=null) {
    if (!text || limit < 30) return;
    const c=this.ctx;
    let shown=text;
    while (shown.length>2 && c.measureText(shown).width>limit) shown=shown.slice(0,-2)+"…";
    const width=c.measureText(shown).width;
    const left=clip(x,9,this.size.w-width-11), top=clip(y,53,this.size.h-26);
    if (background) {
      c.fillStyle=background;
      c.beginPath(); c.roundRect(left-6,top-11,width+12,18,4);c.fill();
    }
    c.fillStyle=color;c.fillText(shown,left,top+3);
  }

  draw() {
    const {canvas,ctx:c}=this;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w || !h) return;
    const ratio=Math.min(2.5,window.devicePixelRatio || 1);
    if (canvas.width!==Math.round(w*ratio) || canvas.height!==Math.round(h*ratio)) {
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    }
    this.size={w,h};
    c.setTransform(ratio,0,0,ratio,0,0);
    const shade=c.createRadialGradient(w*.50,h*.54,0,w*.49,h*.55,w*.67);
    shade.addColorStop(0,"#142748");shade.addColorStop(.64,"#0b172d");shade.addColorStop(1,"#080f21");
    c.fillStyle=shade;c.fillRect(0,0,w,h);
    c.font='11px system-ui,"Yu Gothic UI","Noto Sans CJK JP",sans-serif';
    const domain=this.domain*1.27;
    for (let i=-6;i<=6;i++) {
      const t=i*domain/6,color=i===0?"#5576a47a":"#5576a438";
      this.line(this.coordinates(-domain,t),this.coordinates(domain,t),color);
      this.line(this.coordinates(t,-domain),this.coordinates(t,domain),color);
    }
    const origin=this.coordinates(0,0,0);
    const axes=[[domain,0,0],[0,domain,0],[0,0,domain]];
    axes.forEach((direction,i)=>{
      if ((i===2 && !this.depth) || this.axisStatus[i]!=="ok") return;
      const hi=this.coordinates(...direction);
      const lo=this.coordinates(...direction.map(v=>-v));
      c.setLineDash([4,4]);this.line(lo,origin,plane[i]+"9e");c.setLineDash([]);
      this.line(origin,hi,plane[i]+"aa",1.5);
      c.fillStyle=plane[i];c.beginPath();c.arc(...hi,3,0,Math.PI*2);c.fill();
      const tag=["X","Y","Z"][i], labels=this.axes[i] || [];
      const limit=Math.min(w*.27,172);
      this.label(tag+"＋ "+(labels[1] || "正側"),hi[0]+7,hi[1]-3,plane[i],limit,"#0b1933e6");
      if(labels[0]) this.label(tag+"− "+labels[0],lo[0]-64,lo[1]+12,plane[i],limit,"#0b1933e6");
    });

    this.hits=[];
    const dots=[], cells=new Set();
    let chosen=null, index=0;
    for (const p of this.points) {
      const [x,y]=this.coordinates(p.x,p.y,p.z);
      if (x < -9 || x > w+9 || y < -9 || y > h+9) continue;
      const hit={id:p.id,x,y,point:p};
      this.hits.push(hit);
      if (p.id===this.selected) { chosen=hit;continue; }
      const key=Math.round(x/4)+":"+Math.round(y/4)+":"+p.kind;
      if (cells.has(key)) continue;
      cells.add(key);dots.push(hit);
    }
    for (const {x,y,point:p} of dots) {
      const dense=this.hits.length>240,r=dense?2:(p.kind==="procedure" ? 4.3 : 3.2);
      c.globalAlpha=dense?.66:.92;
      c.fillStyle=tones[p.kind] || tones.concept;
      c.beginPath();
      if (p.kind==="procedure") { c.moveTo(x,y-r-1);c.lineTo(x+r+1,y);c.lineTo(x,y+r+1);c.lineTo(x-r-1,y);c.closePath(); }
      else c.arc(x,y,r,0,Math.PI*2);
      c.fill();c.globalAlpha=1;
      // Labels are sparse, and their placement doesn't modify the point's data.
      if (dots.length<21 && index++<12 && x>35 && x<w-90 && y>64 && y<h-43 &&
          !dots.some(q=>q.point.id!==p.id && Math.abs(q.y-y)<10 && Math.abs(q.x-x)<62)) {
        this.label(p.label,x+9,y-5,"#c9d9eb",Math.min(w*.24,130),"#081324ab");
      }
    }
    if (chosen) {
      const {x,y,point:p}=chosen, floor=this.coordinates(p.x,p.y,0);
      if(this.depth && Math.abs(y-floor[1])>2){c.setLineDash([3,4]);this.line(floor,[x,y],"#79e5c38e");c.setLineDash([]);}
      c.beginPath();c.arc(x,y,15,0,Math.PI*2);c.strokeStyle="#92f7d45c";c.lineWidth=1.5;c.stroke();
      c.beginPath();c.arc(x,y,8,0,Math.PI*2);c.fillStyle="#83f2d1";c.fill();c.lineWidth=2;c.strokeStyle="#e0fff9";c.stroke();
      c.font='bold 12px system-ui,"Yu Gothic UI","Noto Sans CJK JP",sans-serif';
      this.label(p.label,x+14,y-13,"#e4fff4",Math.min(w*.57,280),"#153d41ef");
    }
  }
}
