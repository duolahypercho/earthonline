"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const summary=window.streetReview;
  const manifest=summary?.sites;
  const all=summary?.issues;
  const name={conflict:"Conflict",review:"Check",estimate:"Estimate"};
  const stateName={todo:"Open",active:"Researching",done:"Reviewed"};
  const storage="earth-street-review.v1";
  const archive=new Map();
  const retained=()=>[...Object.values(notes),...archive.values()];
  const svgNS="http://www.w3.org/2000/svg";
  const dataset=Object.create(null);
  const pending=new Map();
  let category="", current, activeList=[], notes=Object.create(null), wide=false;
  const node=(parent,tag,text,className)=>{
    const el=document.createElement(tag);
    if(text!==undefined)el.textContent=text;
    if(className)el.className=className;
    parent.appendChild(el);
    return el;
  };
  function notice(msg) {
    $("notice").textContent=msg;
    $("notice").hidden=!msg;
  }
  if(!manifest||!all){ notice("The local review files could not be loaded. Open review.html in the full sandbox folder.");return; }
  window.reviewTiles=Object.create(null);
  window.streetPlans=Object.create(null);
  const byID=new Map(all.map(r=>[r.id,r]));
  const status=r=>notes[r.id]?.status||"todo";
  const site=r=>manifest[r.site].name;
  function readNotes(raw) {
    if(raw?.version!==1||!Array.isArray(raw.notes))throw new Error("Not a street review file.");
    const accepted=Object.create(null);
    const held=[];
    for(const n of raw.notes) {
      if(!n||typeof n.id!=="string"||typeof n.version!=="string"||
         typeof n.status!=="string"||!Object.hasOwn(stateName,n.status)||
         typeof n.note!=="string"||n.note.length>4500)throw new Error("Invalid note.");
      if(!byID.has(n.id)||n.version!==byID.get(n.id).version){
        held.push({id:n.id,note:n.note,status:n.status,version:n.version});continue;
      }
      accepted[n.id]={id:n.id,note:n.note,status:n.status,version:n.version};
    }
    for(const n of held)archive.set(JSON.stringify([n.id,n.version,n.note,n.status]),n);
    return {accepted,stale:held.length};
  }
  try {
    const data=localStorage.getItem(storage);
    if(data){
      const {accepted,stale}=readNotes(JSON.parse(data));notes=accepted;
      if(stale)notice(stale+" notes held back because the source records changed.");
    }
  }catch(e){$("local").textContent="Use Export queue to keep notes when you close this page.";}
  function persist(){
    try{
      localStorage.setItem(storage,JSON.stringify({version:1,notes:retained()}));
      $("local").textContent="Saved on this device. Notes never modify street geometry.";
    }catch(e){$("local").textContent="Use Export queue to keep notes when you close this page.";}
  }
  function editNote(relist) {
    if(!current)return;
    const {id,version}=current;
    const note=$("note").value, state=$("status").value;
    if (!note&&state==="todo")delete notes[id];
    else notes[id]={id,version,note,status:state};
    persist();
    if(relist)filter(false);
  }
  $("note").oninput=()=>editNote(false);
  $("status").onchange=()=>editNote(true);
  const load=(url)=>{
    if(pending.has(url))return pending.get(url);
    const result=new Promise((ok,fail)=>{
      const script=document.createElement("script");
      script.src=url;script.onload=ok;script.onerror=()=>{pending.delete(url);fail(new Error("Missing "+url));};
      document.head.appendChild(script);
    });
    pending.set(url,result);return result;
  };
  async function tile(id) {
    if(!Object.hasOwn(manifest,id)||!/^place_\d+$/.test(id))throw new Error("Unknown street");
    if(!dataset[id]){
      await Promise.all([load("review/"+id+".js"), load("plans/"+id+".js")]);
      const detail=window.reviewTiles[id], map=window.streetPlans[id];
      if(!detail||!map||detail.mesh!==manifest[id].mesh||detail.mesh!==map.mesh)throw new Error("The plan and street revisions differ.");
      dataset[id]={map,detail};
    }
    return dataset[id];
  }
  const matches=(r,q)=>!q||[site(r),r.title,r.summary,r.family,r.kind,r.site,r.id,r.location,...r.refs,...r.ways,...r.relations,...r.nodes]
      .filter(Boolean).join(" ").toLocaleLowerCase().includes(q);
  const chip=(holder,r,selected=false)=>{
    const st=status(r);
    const badge=node(holder,"span",!selected&&st!=="todo"?stateName[st]:name[r.severity],"flag-state");
    badge.dataset.type=!selected&&st==="done"?"done":r.severity;
  };
  const label=r=>r.location || (r.ways.length?"Way "+r.ways[0]:r.refs[0]||r.family);
  function totals() {
    $("count-strip").replaceChildren();
    for(const [value,title] of [["","All findings"],["conflict","Conflicts"],["review","To check"],["estimate","Estimates"]]) {
      const b=node($("count-strip"),"button",title);
      node(b,"b",value?(summary.counts.severity[value]||0):all.length);
      b.dataset.type=value;b.setAttribute("aria-pressed",String(category===value));
      b.onclick=()=>{category=category===value?"":value;filter(true);};
    }
  }
  function filter(reset=false, preferred="") {
    const q=$("query").value.toLocaleLowerCase().trim(), a=$("area").value,t=$("kind").value,s=$("stage").value;
    const old=$("entries").scrollTop;
    activeList=all.filter(r=>(!a||a===r.site)&&(!t||t===r.family)&&(!s||s===status(r))&&(!category||category===r.severity)&&matches(r,q));
    $("matches").textContent=activeList.length+" of "+all.length+" findings";
    $("entries").replaceChildren();
    for(const r of activeList) {
      const b=node($("entries"),"button");b.id="item-"+r.id;
      const line=node(b,"span",site(r));chip(line,r);
      node(b,"strong",r.title);
      node(b,"small",r.summary||label(r)+" · "+(r.area==="context"?"Outer area":r.family));
      b.onclick=()=>pick(r,true);
    }
    totals();
    const chosen=activeList.find(r=>r.id===preferred)||(!reset&&activeList.find(r=>r.id===current?.id))||activeList[0];
    $("entries").scrollTop=reset?0:old;
    if(current?.id===chosen?.id && current && !reset) {
      $("item-"+current.id)?.setAttribute("aria-current","true");
      updateArrows();
    } else pick(chosen,false);
  }
  function updateArrows(){
    const i=activeList.findIndex(r=>r.id===current?.id);
    $("previous").disabled=i<1;$("next").disabled=i>=activeList.length-1;
  }
  function skip(n){
    const i=activeList.findIndex(r=>r.id===current?.id)+n;
    if(i>=0 && i<activeList.length)pick(activeList[i],true);
  }
  $("previous").onclick=()=>skip(-1); $("next").onclick=()=>skip(1);
  for(const [k,v] of Object.entries(manifest))node($("area"),"option",v.name).value=k;
  for(const topic of Object.keys(summary.counts.family))node($("kind"),"option",topic).value=topic;
  ["area","kind","stage"].forEach(id=>$(id).onchange=()=>filter(true));
  $("query").oninput=()=>filter(true);
  function clearFilters(id=""){
    for(const id of ["query","area","kind","stage"])$(id).value="";
    category="";filter(true,id);
  }
  $("clear").onclick=()=>clearFilters();
  const color={walls:"#b3baae",road:"#fffef7",walk:"#ebecdf",median:"#a8bc91",bike:"#8fc9b0",zebra:"#899893",paint:"#a1afa9",rails:"#746979"};
  function mapIt(){
    if(!current||!dataset[current.site])return;
    const svg=$("region");
    const {detail,map}=dataset[current.site];
    const r=current;
    const rect=svg.getBoundingClientRect(),aspect=Math.max(1,rect.width/Math.max(rect.height,1));
    const focus=r.point||[0,0], full=wide||!r.point;
    const height=full?2*Math.max(detail.radius+4,Math.abs(focus[0])/aspect+12,Math.abs(focus[1])+12):Math.min(96,Math.max(65,rect.height/4));
    const width=height*aspect,mid=full?[0,0]:focus, unit=rect.height/height;
    svg.setAttribute("viewBox",[mid[0]-width/2,mid[1]-height/2,width,height].join(" "));
    svg.replaceChildren();
    function add(tag,attrs) {
      const e=document.createElementNS(svgNS,tag);
      for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
      svg.appendChild(e);return e;
    }
    for(const [k,paint]of Object.entries(color)){
      const d=map.layers[k];
      if(d)add("path",{d,fill:paint,"fill-rule":"evenodd"});
    }
    function line(xy,stroke,sw=3,dashes="none"){
      if(!xy?.length)return;
      add("polyline",{points:xy.map(pt=>pt.join(",")).join(" "),fill:"none",stroke,
        "stroke-width":sw,"stroke-dasharray":dashes,"vector-effect":"non-scaling-stroke",
        "stroke-linecap":"round","stroke-linejoin":"round"});
    }
    line(map.guide,"white",5);line(map.guide,"#1d5c46",3,"6 6");
    for(const id of r.ways){
      const points=detail.context[id]?.line;
      line(points,"#fffcf8",6);line(points,"#cf4b22",3.5);
    }
    const support=r.evidence?.support;
    const approaches=r.evidence?.inspection?.approaches||[];
    $("supported").hidden=support?.status!=="offset_supported"&&!approaches.length;
    if(support?.status==="offset_supported"){
      const trace=support.evidence.trace_xy_m.map(([east,north])=>[east,-north]);
      line(trace,"white",4);line(trace,"#175698",2.5);
    }
    for(const approach of approaches){
      const path=[approach.at,approach.end].map(([x,y])=>[x,-y]);
      line(path,"#fffefb",6);line(path,"#175698",3.5);
      const [cx,cy]=path[0];
      add("circle",{cx,cy,r:3/unit,fill:"#175698",stroke:"white","stroke-width":1/unit});
    }
    for(const [point,plates] of map.signs||[]){
      if(plates.some(p=>r.refs.includes(p[1])))add("circle",{cx:point[0],cy:point[1],r:5/unit,stroke:"white","stroke-width":1.4/unit,fill:"#183931"});
    }
    if(r.point){
      const [cx,cy]=r.point;
      add("circle",{cx,cy,r:17/unit,fill:"#ec5c2828",stroke:"#b13814","stroke-width":1/unit});
      add("circle",{cx,cy,r:7/unit,fill:"#ca451c",stroke:"white","stroke-width":2.5/unit});
    }
    const metres=[5,10,20,50,100].filter(m=>unit*m<=75).pop()||5;
    $("scale-bar").replaceChildren();node($("scale-bar"),"i").style.width=metres*unit+"px";
    $("scale-bar").append(metres+" m");
    $("extent").textContent=wide?"Close view":"Full area";$("extent").disabled=!r.point;
    $("extent").setAttribute("aria-pressed",String(wide));
    svg.setAttribute("aria-label",site(r)+" · "+label(r)+(r.point?" at marked point":" overview, exact location unknown"));
  }
  $("extent").onclick=()=>{wide=!wide;mapIt();};
  const reframe=()=>requestAnimationFrame(mapIt); window.addEventListener("resize",reframe);
  function present(r,detail){
    $("site").textContent=[site(r),r.family,r.area==="context"?"Outer area":"",r.area==="unlocated"?"Position unknown":""].filter(Boolean).join(" · ");
    $("problem").textContent=r.title;$("description").textContent=r.detail||r.summary||label(r);
    $("instruction").textContent=r.reason;
    $("severity").replaceChildren();chip($("severity"),r,true);
    $("links").replaceChildren();
    for(const [kind,vals] of [["relation",r.relations],["node",r.nodes],["way",r.ways]]){
      for(const id of vals){
        if(!/^\d+$/.test(id)){node($("links"),"span",id);continue;}
        const a=node($("links"),"a",kind+" "+id+" ↗");a.href="https://www.openstreetmap.org/"+kind+"/"+id;
        a.rel="noopener noreferrer";a.target="_blank";
      }
    }
    const inspection=r.evidence?.inspection;
    const sources=new Map();
    for(const a of inspection?.approaches||[]){
      for(const id of Object.keys(a.osm_outline_overlap_m))sources.set(id,"Footprint");
    }
    for(const id of Object.keys(inspection?.touching_osm_ways||{})){
      if(inspection.touching_osm_ways[id]?.foot==="customers")sources.set(id,"Customer path");
    }
    for(const [id,title]of sources)if(/^\d+$/.test(id)){
      const a=node($("links"),"a",title+" "+id+" ↗");
      a.href="https://www.openstreetmap.org/way/"+id;a.target="_blank";a.rel="noopener noreferrer";
    }
    for(const v of r.refs)node($("links"),"span",v);
    $("jump").hidden=!r.at;
    if(r.at){
      $("jump").href="index.html?frame="+r.at+"#"+r.site;
      $("jump").textContent="Closest frame · "+r.distance.toFixed(1)+" m away ↗";
    }
    const paper=$("dated"), survey=r.dated_evidence;
    paper.hidden=!survey;paper.replaceChildren();
    if(survey){
      node(paper,"strong","Field update · "+survey.confirmed_on);
      node(paper,"p",survey.summary+" "+survey.caution);
      const links=node(paper,"div");
      for(const s of survey.sources){
        const url=new URL(s.url);
        if(url.protocol!=="https:")continue;
        const a=node(links,"a",s.title+" ↗");
        a.href=url.href;a.target="_blank";a.rel="noopener noreferrer";a.title=s.date;
      }
    }
    $("basis").replaceChildren();
    for(const k of r.ways){
      const {tags,model}=detail.context[k]||{};
      if(!tags)continue;
      const block=node($("basis"),"div",undefined,"fact");
      node(block,"strong",tags.name||"Way "+k);
      const pairs=node(block,"div",undefined,"tags");
      const keys=new Set(["highway","construction","oneway","lanes","lanes:forward","lanes:backward","lanes:both_ways","lane_markings","width","layer","bridge","tunnel",
        ...Object.keys(r.evidence?.tags||{})]);
      if(r.family==="Cycling")Object.keys(tags).filter(t=>t.includes("cycleway")).forEach(t=>keys.add(t));
      if(r.family==="Walking")["footway","sidewalk","surface","access"].forEach(t=>keys.add(t));
      let emitted=0;
      for(const k of keys)if(tags[k]!==undefined){node(pairs,"code",k+"="+tags[k]);emitted++;}
      if(!emitted)node(pairs,"code",tags.highway?"highway="+tags.highway:"No matching road tags");
      if(r.kind==="lane_count_conflict"||r.kind==="oneway_width_only"){
        node(pairs,"code","Modeled lanes "+model.lanes);
        if(!Object.hasOwn(tags,"lanes"))node(pairs,"code","OSM lane count unspecified");
      }
    }
    $("raw").textContent=JSON.stringify({street:site(r),id:r.id,ways:Object.fromEntries(r.ways.map(k=>{
      const {tags,model}=detail.context[k]||{};return [k,{tags,model}];
    })),evidence:r.evidence,dated_evidence:survey,osm_sha256:detail.osm,geometry_sha256:detail.mesh},null,2);
    $("raw").parentElement.open=false;
    $("note").value=notes[r.id]?.note||"";$("status").value=status(r);
  }
  async function pick(r,moved){
    const previousHash=location.hash;
    current=r;wide=false;
    $("item").hidden=!r;$("empty").hidden=!!r;
    updateArrows();
    $("extent").disabled=true;
    if(!r){
      delete $("item").dataset.key;
      $("item").setAttribute("aria-busy","false");
      return;
    }
    const host=$("entries"),choice=$("item-"+r.id);
    for(const row of host.querySelectorAll('[aria-current="true"]'))row.removeAttribute("aria-current");
    choice.setAttribute("aria-current","true");
    if(moved){
      const a=host.getBoundingClientRect(),b=choice.getBoundingClientRect();
      if(b.top<a.top)host.scrollTop+=b.top-a.top;
      if(b.bottom>a.bottom)host.scrollTop+=b.bottom-a.bottom;
    }
    $("item").setAttribute("aria-busy","true");
    $("status").disabled=$("note").disabled=true;
    try{
      const {detail}=await tile(r.site);
      if(r.id!==current?.id)return;
      const linked=detail.issues.find(f=>f.id===r.id&&f.version===r.version);
      if(!linked)throw new Error("Inconsistent issue list. Rebuild the review index.");
      current=linked;present(current,detail);mapIt();
      $("item").dataset.key=r.id;
      $("item").setAttribute("aria-busy","false");$("status").disabled=$("note").disabled=false;
      if(location.hash===previousHash)try{history.replaceState(null,"","#"+r.id);}catch(e){}
      if(moved&&matchMedia("(max-width:870px)").matches)$("item").scrollIntoView({block:"start"});
    }catch(err){
      if(current?.id===r.id){$("item").hidden=true;notice("Could not open the selected finding. "+err.message);}
    }
  }
  $("save").onclick=async()=>{
    $("save").disabled=true;
    try{
      const issues=[];
      for(const id of Object.keys(manifest)){
        const t=await tile(id);
        for(const r of t.detail.issues){
          issues.push({...r,status:status(r),source_ways:Object.fromEntries(r.ways.map(k=>[k,t.detail.context[k]]))});
        }
      }
      const make={version:1,exported:new Date().toISOString(),notes:retained(),
        sites:manifest,attribution:summary.attribution,scope:"All sites, including findings hidden by filters",issues};
      const blob=new Blob([JSON.stringify(make,null,2)],{type:"application/json"});
      const anchor=node(document.body,"a");anchor.download="street-review.json";
      const url=URL.createObjectURL(blob);anchor.href=url;anchor.click();anchor.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
      notice("Exported "+issues.length+" findings with source IDs and notes.");
    }catch(e){notice("Export failed. "+e.message);}
    finally{$("save").disabled=false;}
  };
  $("restore").onclick=()=>$("sourcefile").click();
  $("sourcefile").onchange=async e=>{
    try{
      const file=e.target.files[0];if(!file)return;
      if(file.size>25000000)throw new Error("Review file exceeds 25 MB.");
      const {accepted,stale}=readNotes(JSON.parse(await file.text()));
      const selected=current?.id;
      Object.assign(notes,accepted);
      persist();filter(true,selected);
      const count=Object.keys(accepted).length;
      notice("Imported "+count+(count===1?" note.":" notes.")+
        (stale?" "+stale+" kept in the export only because the evidence changed.":""));
    }catch(err){notice("Could not import notes. "+err.message);}
    finally{e.target.value="";}
  };
  const stats=Object.values(manifest).map(a=>a.stats);
  const total=k=>stats.reduce((a,b)=>a+b[k],0);
  $("source-total").textContent=total("ways")+" road and path records · "+total("rails")+" rail ways · "+total("connections")+" approaches";
  window.addEventListener("hashchange",event=>{
    const id=(event.newURL?new URL(event.newURL).hash:location.hash).slice(1);
    if(!byID.has(id))return;
    if(!$("item-"+id))clearFilters(id);
    else pick(byID.get(id),false);
  });
  filter(true,location.hash.slice(1));
})();
