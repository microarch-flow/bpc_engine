/* The graph describes logical tensors and dependencies. All coordinates belong to
   the current module. Changing the amount of visible detail never re-lays it out. */
const NS = "http://www.w3.org/2000/svg";
export const kindLabels = {input:"输入", weight:"权重", tensor:"中间张量", cache:"缓存", constant:"常量", output:"输出", op:"算子"};
export const categoryLabels = {dense:"稠密矩阵", elementwise:"逐元素", reduction:"规约", index:"索引／切片", layout:"布局变换", cachewrite:"缓存写入"};
const palette = (fill,stroke,ink) => ({fill,stroke,ink});
export const kindColors = {
  input:palette("#edf4fc","#8cafd4","#315f92"), weight:palette("#fff7e9","#d6ae72","#8e5d21"),
  tensor:palette("#eff8f5","#91bcae","#246f63"), cache:palette("#f5f0fc","#b39bcf","#735498"),
  constant:palette("#f1f4f9","#abb9c9","#52677e"), output:palette("#eaf6f1","#81b29e","#236c54"),
  op:palette("#f5f6fa","#969fb0","#435066")
};
export const categoryColors = {
  dense:palette("#e3efff","#4e83c1","#214d85"), elementwise:palette("#e0f6ec","#3a9270","#205e48"),
  reduction:palette("#eee7fc","#8664b4","#62418c"), index:palette("#fff0cf","#b0862a","#785014"),
  layout:palette("#e8eef1","#758792","#3e5360"), cachewrite:palette("#ffe8e2","#c27561","#923f30")
};
const glyphs = {
  tensor:"M2 5l6-3 6 3v6l-6 3-6-3z M2 5l6 3 6-3 M8 8v6",
  input:"M2 8h8m-3-3 3 3-3 3 M9 2.5h4.5v11H9",
  weight:"m2 5 6-3 6 3-6 3z M2 8l6 3 6-3 M2 11l6 3 6-3",
  cache:"M2.5 4c0-3 11-3 11 0s-11 3-11 0zm0 0v7.5c0 3 11 3 11 0V4 M2.5 8c0 3 11 3 11 0",
  constant:"M2 8h2.5l2-4 3 8 2-4H14", output:"M7 2.5H2.5v11H7 M5 8h8.5m-3-3 3 3-3 3",
  module:"M2 3h12v10H2z M5 7h6m-3-2 3 2-3 2", dense:"M2 4v8h4 M14 4v8h-4 M6 5.5l4 5m0-5-4 5",
  reduction:"M12 3H4l4.1 5L4 13h8", elementwise:"M2 11h3l2-7 3 9 2-5h2",
  index:"M5 3H2v10h3 M11 3h3v10h-3 M6 8h4", layout:"M2 4h9m-2-2 2 2-2 2 M14 12H5m2-2-2 2 2 2",
  cachewrite:"M2 4h9 M2 8h5 M2 12h5 M11.5 7v7m-3.5-3.5h7"
};
const css = `
.viewer-graph text{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;user-select:none}
.viewer-graph .gv-section{stroke:#bac4d3;stroke-dasharray:4 5;fill:#f7f9fc;fill-opacity:.42}
.viewer-graph .gv-section-name{font-size:13px;font-weight:650;fill:#536278}
.viewer-graph .gv-line{fill:none;stroke:#8d9cad;stroke-width:1.4;stroke-linecap:round;stroke-linejoin:round}
.viewer-graph .gv-weight{stroke:#b5a077}
.viewer-graph .gv-line.gv-hot{stroke:#6557c5;stroke-width:2.5}
.viewer-graph .gv-node{cursor:pointer;outline:none}
.viewer-graph .gv-ring{fill:none;stroke:#675dcc;stroke-width:2;opacity:0}
.viewer-graph .gv-node:hover .gv-ring,.viewer-graph .gv-neighbor .gv-ring{opacity:.48}
.viewer-graph .gv-selected .gv-ring,.viewer-graph .gv-node:focus-visible .gv-ring{opacity:1;stroke-width:2.4}
.viewer-graph .gv-node:focus-visible .gv-ring{stroke-dasharray:3 2}
.viewer-graph .gv-label{font-size:14px;font-weight:620}
.viewer-graph .gv-tensor .gv-label,.viewer-graph .gv-shape{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono","PingFang SC",monospace}
.viewer-graph .gv-shape{font-size:12px;fill:#465c6d}
`;
const widthOf = (s, size) => Array.from(s).reduce((w,c)=>w+size*(
  /[\u2e80-\uffef]/u.test(c)?1:.64),0);
function fitText(s,size,max) {
  if (widthOf(s,size)<=max) return s;
  let result="";
  for(const c of s) {if(widthOf(result+c+"…",size)>max) break;result+=c}
  return result+"…";
}
function topology(items, edges) {
  const before=new Map(items.map(i=>[i,0])), after=new Map(items.map(i=>[i,[]]));
  for(const [a,b] of edges){before.set(b,before.get(b)+1);after.get(a).push(b)}
  const ordered=items.filter(i=>!before.get(i));
  for(let i=0;i<ordered.length;i++) for(const j of after.get(ordered[i])){
    before.set(j,before.get(j)-1);if(!before.get(j)) ordered.push(j);
  }
  return ordered;
}
function levels(order, parents) {
  const level=new Map();
  for(const id of order) level.set(id,Math.max(0,...parents(id).map(p=>level.get(p)+1)));
  return level;
}
const byId = items => new Map(items.map(n=>[n.id,n]));
function logicalGraph(module) {
  const nodes=module.nodes.map(n=>({...n,parents:[],children:[]}));
  const names=byId(nodes), unique=new Set(), edges=[];
  for(const [a,b] of module.edges){
    const key=JSON.stringify([a,b]);
    if(unique.has(key)) continue;
    if(!names.has(a)||!names.has(b)) throw new Error("计算图存在未知张量或算子");
    unique.add(key);edges.push([a,b]);names.get(a).children.push(b);names.get(b).parents.push(a);
  }
  const order=topology([...names.keys()],edges);
  if(order.length!==nodes.length) throw new Error("计算图包含循环依赖");
  for(const n of nodes){
    n.form=fitText(String(n.label),14,206);
    n.shapeText=fitText(String(n.shape||"").replace(/,\s*/g,", "),12,204);
    n.w=Math.ceil(Math.max(78,widthOf(n.form,14)+42+(n.target?14:0),widthOf(n.shapeText,12)+20));
    n.h=n.shapeText?48:36;
  }
  return {nodes,names,edges,order};
}
/* Untagged inputs and outputs can surround two parallel tagged stages.
   Their stage ancestry separates the common prefix and suffix. */
function groupNodes(graph){
  const {nodes,names,order,edges}=graph;
  const ancestry=new Map(), keys=new Map(), groups=new Map();
  for(const id of order){
    const n=names.get(id), roots=new Set(n.parents.flatMap(p=>[...ancestry.get(p)]));
    const childStages=n.children.map(k=>names.get(k).stage||"");
    const singleReaderStage=!n.parents.length && ["weight","constant","cache"].includes(n.kind)
      && childStages.length && childStages.every(v=>v===childStages[0]) && childStages[0];
    const stage=n.stage || singleReaderStage || "";
    const key=stage?"group:"+stage:"free:"+JSON.stringify([...roots].sort());
    if(stage) roots.add(stage);
    ancestry.set(id,roots);keys.set(id,key);
    if(!groups.has(key)) groups.set(key,{key,title:stage,nodes:[],parents:[]});
    groups.get(key).nodes.push(n);
  }
  const links=new Set();
  for(const [a,b] of edges){
    const u=keys.get(a),v=keys.get(b);
    if(u!==v) links.add(JSON.stringify([u,v]));
  }
  const pairs=[...links].map(s=>JSON.parse(s));
  const sorted=topology([...groups.keys()],pairs);
  // Interleaved stages do not admit disjoint stage frames; preserve the DAG.
  if(sorted.length!==groups.size) return [[{title:"",nodes}]];
  for(const [a,b] of pairs) groups.get(b).parents.push(a);
  const groupLevel=levels(sorted,id=>groups.get(id).parents), bands=[];
  for(const id of sorted) (bands[groupLevel.get(id)]??=[]).push(groups.get(id));
  return bands;
}
function layoutGroup(group) {
  const list=group.nodes, local=byId(list);
  const sidecars=new Map(), attached=new Set();
  for(const n of list){
    if(n.kind!=="weight"||n.parents.length||n.children.length!==1||!local.has(n.children[0])) continue;
    const op=n.children[0], mates=sidecars.get(op)||[];
    if(mates.length<2){mates.push(n);sidecars.set(op,mates);attached.add(n.id)}
  }
  const active=list.filter(n=>!attached.has(n.id));
  const deps=id=>local.get(id).parents.filter(p=>local.has(p)&&!attached.has(p));
  const internalEdges=active.flatMap(n=>deps(n.id).map(p=>[p,n.id]));
  const ordered=topology(active.map(n=>n.id),internalEdges);
  const layer=levels(ordered,deps);
  for(const n of active){
    if(deps(n.id).length || n.kind==="op" || n.parents.length) continue;
    const readers=n.children.filter(c=>layer.has(c));
    if(readers.length) layer.set(n.id,Math.max(0,Math.min(...readers.map(c=>layer.get(c)))-1));
  }
  const rows=[];
  for(const n of active)(rows[layer.get(n.id)]??=[]).push(n);
  // Reorder siblings by the position of their neighbors in preceding/following rows.
  const position=new Map();
  const remember=row=>row.forEach((n,i)=>position.set(n.id,(i+.5)/row.length));
  rows.forEach(remember);
  for(let sweep=0;sweep<4;sweep++){
    const forward=sweep%2===0;
    for(const row of forward?rows:[...rows].reverse()){
      const rank=new Map(row.map(n=>{
        const refs=(forward?n.parents:n.children).filter(i=>position.has(i));
        return [n.id,refs.length?refs.reduce((v,i)=>v+position.get(i),0)/refs.length:position.get(n.id)];
      }));
      row.sort((a,b)=>rank.get(a.id)-rank.get(b.id));remember(row);
    }
  }
  const pad=20, top=group.title?47:12;
  let left=0,right=0,y=top;
  for(const row of rows){
    let rightEdge=0;
    const all=[];
    for(const n of row){
      const [l,r]=sidecars.get(n.id)||[];
      const reserveLeft=l?l.w+22:0, reserveRight=r?r.w+22:0;
      n.x=rightEdge+reserveLeft+n.w/2;
      rightEdge=n.x+n.w/2+reserveRight+34;all.push(n);
      if(l){l.x=n.x-n.w/2-22-l.w/2;all.push(l)}
      if(r){r.x=n.x+n.w/2+22+r.w/2;all.push(r)}
    }
    const center=(row[0].x+row[row.length-1].x)/2;
    const h=Math.max(...all.map(n=>n.h));
    for(const n of all){
      n.x-=center;n.y=y+h/2;
      left=Math.min(left,n.x-n.w/2);right=Math.max(right,n.x+n.w/2);
    }
    y+=h+32;
  }
  group.w=Math.ceil(Math.max(right-left+pad*2,group.title?widthOf(group.title,13)+42:0));
  group.h=Math.ceil(y-32+16);
  for(const n of list)n.x+=pad-left;
}
function place(graph) {
  const bands=groupNodes(graph), sections=[];
  if(!bands.length) return {width:320,height:100,sections};
  const gap=30;
  let width=340,y=15;
  for(const groups of bands){
    groups.forEach(layoutGroup);
    width=Math.max(width,groups.reduce((s,g)=>s+g.w+gap,0)-gap+40);
  }
  for(const groups of bands){
    const span=groups.reduce((s,g)=>s+g.w+gap,0)-gap;
    let x=(width-span)/2;
    for(const group of groups){
      if(group.title)sections.push({title:group.title,x,y,w:group.w,h:group.h});
      for(const n of group.nodes){n.x+=x;n.y+=y}
      x+=group.w+gap;
    }
    y+=Math.max(...groups.map(g=>g.h))+30;
  }
  return {width:Math.ceil(width),height:Math.ceil(y-13),sections};
}

const point=(x,y)=>({x,y});
const rect=(x,y,w,h)=>({l:x,t:y,r:x+w,b:y+h});
function simplify(pts) {
  const result=[];
  for(const p of pts){
    const a=result.at(-2), b=result.at(-1);
    if(b && b.x===p.x && b.y===p.y) continue;
    if(a && ((a.x===b.x&&b.x===p.x)||(a.y===b.y&&b.y===p.y))) result.pop();
    result.push(p);
  }
  return result;
}
function edgePorts(graph){
  const edges=graph.edges.map(([from,to])=>({from,to,a:graph.names.get(from),b:graph.names.get(to)}));
  const side=e=>Math.abs(e.a.y-e.b.y)<2;
  for(const e of edges){
    if(side(e)){
      const sign=e.b.x>e.a.x?1:-1;
      e.start=point(e.a.x+sign*e.a.w/2,e.a.y);e.end=point(e.b.x-sign*e.b.w/2,e.b.y);
      e.s=point(e.start.x+sign*8,e.start.y);e.t=point(e.end.x-sign*8,e.end.y);
    } else {
      const parents=e.b.parents.map(id=>graph.names.get(id)).filter(n=>Math.abs(n.y-e.b.y)>2).sort((a,b)=>a.x-b.x);
      const offset=(parents.indexOf(e.a)-(parents.length-1)/2)*Math.min(13,(e.b.w-24)/parents.length);
      e.start=point(e.a.x,e.a.y+e.a.h/2);e.end=point(e.b.x+offset,e.b.y-e.b.h/2);
      e.s=point(e.start.x,e.start.y+8);e.t=point(e.end.x,e.end.y-8);
    }
  }
  return edges;
}
/* A rectilinear visibility grid includes the free lanes around every node and
   section label. Edges can cross other edges, but cannot cut through a node. */
class Heap {
  constructor(){this.items=[]}
  push(value,score){
    const a=this.items;let i=a.length;a.push([value,score]);
    while(i>0){
      const j=(i-1)>>1;if(a[j][1]<=score)break;
      a[i]=a[j];i=j;
    }
    a[i]=[value,score];
  }
  pop(){
    const a=this.items,head=a[0],tail=a.pop();
    if(a.length){
      let i=0;
      while(i*2+1<a.length){
        let j=i*2+1;if(j+1<a.length&&a[j+1][1]<a[j][1])j++;
        if(a[j][1]>=tail[1])break;
        a[i]=a[j];i=j;
      }a[i]=tail;
    }
    return head[0];
  }
}
function routeEdges(graph,box,edges){
  const obstacles=graph.nodes.map(n=>rect(n.x-n.w/2-5,n.y-n.h/2-5,n.w+10,n.h+10));
  for(const s of box.sections)obstacles.push(rect(s.x+10,s.y+6,widthOf(s.title,13)+18,23));
  const xSet=new Set([5,box.width-5]), ySet=new Set([5,box.height-5]);
  for(const r of obstacles){xSet.add(r.l);xSet.add(r.r);ySet.add(r.t);ySet.add(r.b)}
  for(const {s,t} of edges){xSet.add(s.x);xSet.add(t.x);ySet.add(s.y);ySet.add(t.y);if(s.y<t.y)ySet.add((s.y+t.y)/2)}
  const X=[...xSet].sort((a,b)=>a-b),Y=[...ySet].sort((a,b)=>a-b);
  const xi=new Map(X.map((x,i)=>[x,i])),yi=new Map(Y.map((y,i)=>[y,i]));
  const w=X.length,size=w*Y.length, horizontal=new Uint8Array(size),vertical=new Uint8Array(size);
  for(const r of obstacles){
    const l=xi.get(r.l),right=xi.get(r.r),t=yi.get(r.t),bottom=yi.get(r.b);
    for(let y=t+1;y<bottom;y++)for(let x=l;x<right;x++)horizontal[y*w+x]=1;
    for(let y=t;y<bottom;y++)for(let x=l+1;x<right;x++)vertical[y*w+x]=1;
  }
  const usedH=new Uint16Array(size),usedV=new Uint16Array(size);
  const coordinates=n=>point(X[n%w],Y[Math.floor(n/w)]);
  for(const e of edges){
    const start=yi.get(e.s.y)*w+xi.get(e.s.x), end=yi.get(e.t.y)*w+xi.get(e.t.x);
    const queue=new Heap(),cost=new Map(),previous=new Map();
    const beginAxis=e.s.y===e.start.y?0:1, startState=start*2+beginAxis;
    cost.set(startState,0);queue.push(startState,0);
    let finish;
    while(queue.items.length){
      const state=queue.pop(),cell=Math.floor(state/2),axis=state%2;
      if(cell===end){finish=state;break}
      const x=cell%w,y=Math.floor(cell/w),next=[];
      if(x+1<w&&!horizontal[cell]) next.push([cell+1,0,X[x+1]-X[x],cell]);
      if(x>0&&!horizontal[cell-1]) next.push([cell-1,0,X[x]-X[x-1],cell-1]);
      if(y+1<Y.length&&!vertical[cell]) next.push([cell+w,1,Y[y+1]-Y[y],cell]);
      if(y>0&&!vertical[cell-w]) next.push([cell-w,1,Y[y]-Y[y-1],cell-w]);
      for(const [dest,dir,distance,segment] of next){
        const pos=dest*2+dir;
        const occupied=dir?usedV[segment]:usedH[segment];
        const crossing=dir?usedH[dest]:usedV[dest];
        const newCost=cost.get(state)+distance+(dir===axis?0:13)+occupied*distance*.7+(crossing?4:0);
        if(newCost>=(cost.get(pos)??Infinity))continue;
        previous.set(pos,state);cost.set(pos,newCost);
        const target=coordinates(dest);
        queue.push(pos,newCost+Math.abs(target.x-e.t.x)+Math.abs(target.y-e.t.y));
      }
    }
    if(finish===undefined) throw new Error("计算图连线路径不可达");
    const cells=[];
    for(let p=finish;p!==undefined;p=previous.get(p))cells.push(Math.floor(p/2));
    cells.reverse();
    for(let i=1;i<cells.length;i++){
      const a=cells[i-1],b=cells[i],at=Math.min(a,b);
      (Math.abs(a-b)===1?usedH:usedV)[at]++;
    }
    e.points=simplify([e.start,...cells.map(coordinates),e.end]);
  }
}
function svgNode(tag,attrs,parent,text) {
  const el=document.createElementNS(NS,tag);
  for(const [key,v] of Object.entries(attrs))el.setAttribute(key,v);
  if(text!==undefined)el.textContent=text;
  if(parent)parent.append(el);
  return el;
}
function pathData(points){
  let d="M"+points[0].x+" "+points[0].y;
  for(let i=1;i<points.length-1;i++){
    const a=points[i-1],b=points[i],c=points[i+1];
    const before=Math.hypot(b.x-a.x,b.y-a.y),after=Math.hypot(c.x-b.x,c.y-b.y);
    const radius=Math.min(4,before/2,after/2);
    const x=b.x+(a.x-b.x)*radius/before,y=b.y+(a.y-b.y)*radius/before;
    d+=" L"+x+" "+y+" Q"+b.x+" "+b.y+" "+(b.x+(c.x-b.x)*radius/after)+" "+(b.y+(c.y-b.y)*radius/after);
  }
  return d+" L"+points.at(-1).x+" "+points.at(-1).y;
}
let graphSerial=0;
export function renderGraph(container,module,{selectedId=null,showShapes=false,onSelect=()=>{},onOpenTarget=()=>{}}={}){
  const graph=logicalGraph(module), box=place(graph),edges=edgePorts(graph);
  routeEdges(graph,box,edges);
  const svg=svgNode("svg",{xmlns:NS,class:"viewer-graph",viewBox:`0 0 ${box.width} ${box.height}`,
    width:box.width,height:box.height,role:"group","aria-label":module.title+"计算图"});
  const defs=svgNode("defs",{},svg);svgNode("style",{},defs,css);
  const markerPrefix="vg-arrow-"+(++graphSerial)+"-";
  for(const [name,color] of [["regular","#8d9cad"],["weight","#b5a077"],["active","#6557c5"]]){
    const arrow=svgNode("marker",{id:markerPrefix+name,viewBox:"0 0 8 8",refX:"7.4",refY:4,markerWidth:6.4,markerHeight:6.4,
      markerUnits:"userSpaceOnUse",orient:"auto"},defs);
    svgNode("path",{d:"M.5 .5 7.5 4 .5 7.5z",fill:color},arrow);
  }
  const sections=svgNode("g",{"aria-hidden":"true"},svg);
  for(const s of box.sections){
    svgNode("rect",{class:"gv-section",x:s.x,y:s.y,width:s.w,height:s.h,rx:10},sections);
    svgNode("text",{class:"gv-section-name",x:s.x+16,y:s.y+22},sections,s.title);
  }
  const wires=svgNode("g",{"aria-hidden":"true"},svg);
  for(const e of edges){
    e.marker=e.a.kind==="weight"?"weight":"regular";
    e.el=svgNode("path",{class:"gv-line"+(e.marker==="weight"?" gv-weight":""),"data-from":e.from,"data-to":e.to,
      d:pathData(e.points),"marker-end":`url(#${markerPrefix}${e.marker})`},wires);
  }
  const body=svgNode("g",{},svg);
  for(const n of [...graph.nodes].sort((a,b)=>a.y-b.y||a.x-b.x)){
    const isOp=n.kind==="op", cats=(n.categories||[]).filter(k=>categoryColors[k]);
    const color=(isOp && categoryColors[cats[0]])||kindColors[n.kind]||kindColors.tensor;
    const rx=isOp?0:n.kind==="weight"?13:8;
    const g=svgNode("g",{class:"gv-node "+(isOp?"gv-op":"gv-tensor"),"data-node-id":n.id,
      "data-kind":n.kind,transform:`translate(${n.x} ${n.y})`,tabindex:0,role:"button","aria-pressed":"false",
      "aria-label":[kindLabels[n.kind],n.label,n.shape].filter(Boolean).join(" · ")},body);
    n.el=g;
    svgNode("title",{},g,[n.title,n.shape].filter(Boolean).join(" · "));
    svgNode("rect",{class:"gv-ring",x:-n.w/2-3,y:-n.h/2-3,width:n.w+6,height:n.h+6,rx:isOp?0:rx+3},g);
    svgNode("rect",{x:-n.w/2,y:-n.h/2,width:n.w,height:n.h,rx,fill:color.fill,stroke:color.stroke,"stroke-width":isOp?1.4:1.1},g);
    cats.slice(1).forEach((c,i)=>svgNode("rect",{x:-n.w/2+1.2+i*3.1,y:-n.h/2+1.2,width:3.1,height:n.h-2.4,fill:categoryColors[c].stroke},g));
    const textW=widthOf(n.form,14),x=-(textW+22)/2-(n.target?5:0);
    n.labelGroup=svgNode("g",{},g);
    svgNode("path",{d:glyphs[isOp?(cats[0]||"module"):n.kind]||glyphs.tensor,transform:`translate(${x} -8)`,
      fill:"none",stroke:color.ink,"stroke-width":1.4,"stroke-linecap":"round","stroke-linejoin":"round"},n.labelGroup);
    svgNode("text",{class:"gv-label",x:x+21,y:5,fill:color.ink},n.labelGroup,n.form);
    if(n.target)svgNode("path",{d:"m0 0 3.5 3.5L0 7",transform:`translate(${n.w/2-11} -3.5)`,fill:"none",stroke:color.ink,"stroke-width":1.4},n.labelGroup);
    if(n.shapeText)n.shapeEl=svgNode("text",{class:"gv-shape","text-anchor":"middle",x:0,y:16},g,n.shapeText);
    g.addEventListener("click",event=>{event.stopPropagation();select(n.id);onSelect(n.id)});
    g.addEventListener("dblclick",event=>{if(n.target){event.preventDefault();onOpenTarget(n.target)}});
    g.addEventListener("keydown",event=>{
      if(event.key!==" "&&event.key!=="Enter")return;
      event.preventDefault();event.stopPropagation();
      if(event.altKey&&event.key==="Enter"&&n.target)onOpenTarget(n.target);
      else {select(n.id);onSelect(n.id)}
    });
  }
  function select(id){
    const node=graph.names.get(id);
    const related=new Set(node?[...node.parents,...node.children]:[]);
    for(const n of graph.nodes){
      n.el.classList.toggle("gv-selected",n===node);n.el.classList.toggle("gv-neighbor",related.has(n.id));
      n.el.setAttribute("aria-pressed",String(n===node));
    }
    for(const e of edges){
      const active=e.from===id||e.to===id;e.el.classList.toggle("gv-hot",active);
      e.el.setAttribute("marker-end",`url(#${markerPrefix}${active?"active":e.marker})`);
      if(active)wires.append(e.el);
    }
  }
  function setShapes(show){
    for(const n of graph.nodes){
      if(!n.shapeEl)continue;
      const visible=show===true||show==="all"||n.show_shape!==false;
      n.shapeEl.setAttribute("display",visible?"inline":"none");
      n.labelGroup.setAttribute("transform",visible?"translate(0 -7)":"translate(0 0)");
    }
  }
  container.replaceChildren(svg);select(selectedId);setShapes(showShapes);
  return {svg,width:box.width,height:box.height,select,setShapes,locate(id){
    const n=graph.names.get(id);return n?{x:n.x,y:n.y}:null;
  }};
}
