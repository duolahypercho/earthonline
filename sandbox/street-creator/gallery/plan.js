"use strict";
window.streetPlans = Object.create(null);
(() => {
  const $ = id => document.getElementById(id);
  const modal = $("street-plan"), svg = $("plan-map"), opener = $("see-plan");
  const info = $("plan-info"), tabs = [...modal.querySelectorAll("[data-layer]")];
  const roads = {Lane:"#415e65",Bike:"#117350",Bus:"#8f4338",Rail:"#6d4584",Tunnel:"#272645"};
  const ink = "#164234", color = "#ee662d";
  const buttonText = {roads:"lane", signs:"post", entries:"entrance"};
  const floors = {walls:"#b3b9ac",road:"#fcfaf4",walk:"#e8e5d9",median:"#a8bc91",bike:"#a4d8b8",zebra:"#879287",paint:"#acb4af",rails:"#636374"};
  const types = {store_door:"Shop entrance",garage:"Garage approach",door:"House entrance",public:"Public stairs"};
  function layerOf(k) {
    return ({BikeOnly:"Bike",BusOnly:"Bus",Tramway:"Rail",TunnelBore:"Tunnel"})[k] || "Lane";
  }
  const title = {"All Movements":"All movements","Two Way Left Turn":"Shared left turn","Through Right":"Straight or right","Through Left":"Straight or left","Bus Only":"Bus only","Bike Only":"Bike only","Tram Only":"Rail only"};
  const words = (parent,tag,content,cls) => {
    const el=document.createElement(tag);
    if(cls) el.className=cls;
    el.textContent=content;
    parent.appendChild(el);
    return el;
  };
  const asset = (name,attrs,parent=svg) => {
    const el=document.createElementNS("http://www.w3.org/2000/svg",name);
    Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));
    parent.appendChild(el);
    return el;
  };
  const line = a => "M"+a.map(p=>p.join(",")).join(" ");
  const draw = (d, attrs={}, parent=svg) => asset("path",{d, fill:"none","stroke-linecap":"round","stroke-linejoin":"round",...attrs},parent);
  const group = (i,desc,cls) => asset("g",{"data-at":i,role:"button",tabindex:"0","aria-label":desc,class:cls});
  function resetInfo() {
    const c=data[mode].length;
    info.replaceChildren();
    words(info,"h3",mode==="roads"?"Follow a lane":mode==="signs"?c+" sign supports":data.doors+" entrances"+(c>data.doors?" · "+(c-data.doors)+" public stairways":""));
    words(info,"p",mode==="roads"?"Select a line to read the travel direction and lane width. Each arrow follows the traffic network.":mode==="signs"?"Select a dot to see the plates from top to bottom. The short ticks show which way the plates face.":"Select a path or stairway to check its width and see what it connects.");
    words(info,"p","Drag to move the map. Zoom in to separate nearby features.");
    $("plan-origin").textContent=({roads:"Widths come from the reconstructed cross sections. Tapers can change the local width.",signs:"City sign and transit records. Support positions and heights are fitted to the reconstructed street.",entries:"Routes connect the reconstructed doors with the public walk. Door positions can be inferred."})[mode];
  }
  function inspect(g) {
    svg.querySelector(".chosen")?.classList.remove("chosen");
    g.classList.add("chosen");
    const item=data[mode][Number(g.dataset.at)];
    info.replaceChildren();
    const val = (s,t) => {words(info,"span",s,"measure");words(info,"p",t);};
    if(mode==="roads") {
      const [name,kind,role,width,coords,way]=item;
      const start=coords[0],end=coords.at(-1);
      const a=Math.atan2(end[0]-start[0],start[1]-end[1]);
      const heading=["North","Northeast","East","Southeast","South","Southwest","West","Northwest"][(Math.round(a*4/Math.PI)+8)%8];
      words(info,"h3",name);
      const desc=kind==="TunnelBore"?"Tunnel passage":kind==="SharedYield"?"Shared yield lane":kind==="Alley"?"Alley":title[role]||role;
      words(info,"p",heading+" · "+desc);
      val(width.toFixed(2)+" m","Nominal lane width");
      words(info,"p","Source way "+way);
    } else if(mode==="signs") {
      const panels=item[1];
      words(info,"h3",panels[0][5]||"Transit stop");
      words(info,"p",item[2]+" · "+(panels.length===1?"one plate":panels.length+" plates"));
      const dated=panels.find(p=>p[9]);
      if(dated) words(info,"p",dated[9]);
      panels.forEach(([name,id,source,height,size,street,corner,offset,face,note,arrow])=>{
        const card=document.createElement("article");
        info.appendChild(card);
        const direction={"LEFT ARROW":"← Left","RIGHT ARROW":"Right →","DOWN ARROW":"↓ Down"}[arrow];
        words(card,"b",name);
        if(direction) words(card,"p",direction+" · as seen on the sign");
        words(card,"p",source==="INFERRED_STOP"?"Inferred from the ALL WAY plaque":source+" · "+id);
        words(card,"p",size.map(v=>v.toFixed(2)).join(" × ")+" m · center "+height.toFixed(2)+" m high");
        if(corner) words(card,"p",corner);
        if(Number.isFinite(offset)&&offset>.2)words(card,"p",offset.toFixed(1)+" m from recorded point");
      });
    } else {
      const [id,type,points,width,distance,stairs]=item;
      words(info,"h3",types[type]||"Entrance");
      if(type==="public") {
        words(info,"p","OpenStreetMap "+(stairs.paired?"ways ":"way ")+stairs.ways.join(" and "));
        words(info,"p",stairs.paired?"Two paths share a center handrail.":"One flight between public landings.");
      } else {
        words(info,"p","Building "+id);
        val(width.toFixed(2)+" m","Planned path width");
        val(distance.toFixed(2)+" m","From door to public walk");
      }
      if(stairs){
        val(stairs.lines.length+" steps",stairs.flights===1?"One flight with level landings":"Two flights with a level landing");
        val(stairs.width.toFixed(2)+" m","Tread width including rails");
        words(info,"p",stairs.rise_mm+" mm per riser · "+stairs.height.toFixed(2)+" m total rise");
        words(info,"p",type==="public"?"Riser sizes follow the reconstructed landing heights.":"Stairs are fitted to the surveyed grade and reconstructed doorway.");
      }
    }
    info.parentNode.scrollTop=0;
  }
  function road([name,kind,role,width,coords],i) {
    const color=roads[layerOf(kind)],g=group(i,name+", "+role+", "+width+" metres","lane");
    const d=line(coords);
    draw(d,{stroke:"transparent","stroke-width":2.55},g);
    const path=draw(d,{class:"marker",stroke:color,"stroke-width":.55,"stroke-dasharray":kind==="TunnelBore"?"1.4 .9":"none"},g);
    const length=path.getTotalLength(), count=Math.ceil(length/21);
    if(length<2.1)return;
    for(let j=0;j<count;j++) {
      const at=length*(j+.5)/count;
      const p=path.getPointAtLength(at),q=path.getPointAtLength(at+.15);
      const a=Math.atan2(q.y-p.y,q.x-p.x)*180/Math.PI;
      draw("M-1.4,-.96 L.95,0 L-1.4,.96",{stroke:color,"stroke-width":.56,fill:color,transform:"translate("+p.x+" "+p.y+") rotate("+a+")"},g);
    }
  }
  function sign([[x,y],panels],i) {
    const g=group(i,panels.map(p=>p[0]).join(", "),"post");
    asset("circle",{cx:x,cy:y,r:1.8,fill:"transparent"},g);
    const paint=panels.length>1?"#a43014":ink;
    panels.forEach(a=>draw("M"+x+","+y+"l"+a[8].map(n=>n*2.4).join(","),{stroke:paint,"stroke-width":.39},g));
    asset("circle",{cx:x,cy:y,r:panels.length>1?1.35:1.07,class:"marker",fill:paint,stroke:"white","stroke-width":.25},g);
    if(panels.length>1) {
      const txt=asset("text",{x,y:y+.56,"text-anchor":"middle",fill:"white","font-size":"1.55","font-weight":"700"},g);
      txt.textContent=panels.length;
    }
  }
  function entry([key,kind,pts,w,distance,stairs],i) {
    const g=group(i,(types[kind]||"Entrance")+", "+key,"entry");
    draw(line(pts),{stroke:"transparent","stroke-width":3.4},g);
    const col=stairs?"#8a5425":({store_door:"#a33a24",garage:"#694c84"})[kind]||ink;
    draw(line(pts),{class:"marker",stroke:col,"stroke-width":w,"stroke-opacity":.79},g);
    if(stairs) stairs.lines.forEach(bar=>draw(line(bar),{stroke:"#fff6ed","stroke-width":.125},g));
    if(kind==="public"){
      if(stairs.paired)draw(line(pts),{stroke:"#392313","stroke-width":.14},g);
      return;
    }
    asset("circle",{cx:pts[0][0],cy:pts[0][1],r:1.15,"stroke-width":.25,stroke:"white",fill:col},g);
  }
  let resetTurn,previousView;
  function paint() {
    svg.replaceChildren();
    for(const [name,col] of Object.entries(floors)){
      if(data.layers[name])draw(data.layers[name],{fill:col,"fill-rule":"evenodd"});
    }
    $("plan-guide").hidden=mode==="compact";
    if(mode==="compact") {
      if(!previousView)previousView={center:[...center],width};
      tabs.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.layer===mode)));
      resetTurn=window.compactPlan.paint({id:opener.dataset.site,svg,info,
        fit:(xy,w)=>{center=[...xy];width=w;position();}});
      return;
    }
    if(previousView){
      center=previousView.center;width=previousView.width;position();
      previousView=null;resetTurn=null;
    }
    draw(line(data.guide),{stroke:"white","stroke-width":1.9});
    draw(line(data.guide),{stroke:color,"stroke-width":1.05});
    const palette = mode==="roads"? Object.entries(roads).filter(([key])=>data.roads.some(l=>layerOf(l[1])===key)):
        mode==="signs"?[["One plate",ink],["Stacked signs","#a43014"]]:[["House",ink],["Shop","#a33a24"],["Stairs","#8a5425"],["Garage","#694c84"]].filter(([name])=>data.entries.some(e=>e[5]?name==="Stairs":name===({garage:"Garage",store_door:"Shop"})[e[1]]||(!["garage","store_door"].includes(e[1])&&name==="House")));
    $("plan-key").replaceChildren();
    palette.forEach(([name,col])=>{
      const k=words($("plan-key"),"span","",mode==="roads"?"":"point");
      words(k,"i","").style.background=col;
      k.append(name);
    });
    data[mode].forEach(({roads:road,signs:sign,entries:entry})[mode]);
    tabs.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.layer===mode)));
    resetInfo();
  }
  let data,mode="roads",width=150,center=[0,0],drag,moved=false;
  function position() {
    const ratio=svg.clientHeight/Math.max(1,svg.clientWidth);
    const h=width*ratio;
    const scale=width>190?20:width>84?10:width>40?5:2;
    center=center.map(v=>Math.min(120,Math.max(-120,v)));
    svg.setAttribute("viewBox",[center[0]-width/2,center[1]-h/2,width,h].join(' '));
    $("plan-scale").textContent=scale+" m";
    $("plan-scale").style.width=(scale*svg.clientWidth/width)+"px";
  }
  function fit() {
    if(mode==="compact" && typeof resetTurn==="function"){resetTurn();return;}
    center=[0,0];width=Math.min(440,2*(data.radius+6)*Math.max(1,svg.clientWidth/svg.clientHeight));
    position();
  }
  function zoom(factor,x=.5,y=.5) {
    const saved=width;
    width=Math.max(18,Math.min(460,width*factor));
    center[0]+=(x-.5)*(saved-width);
    center[1]+=(y-.5)*(saved-width)*svg.clientHeight/svg.clientWidth;
    position();
  }
  function load(id) {
    if(window.streetPlans[id])return Promise.resolve(window.streetPlans[id]);
    return new Promise((ok,no)=>{
      const script=document.createElement("script");
      script.src="plans/"+id+".js";
      script.onload=()=>ok(window.streetPlans[id]);
      script.onerror=no;
      document.head.appendChild(script);
    });
  }
  async function open() {
    const id=opener.dataset.site,selected=window.walks.find(w=>w.id===id);
    if(!selected || !/^place_0[1-6]$/.test(id))return;
    for(const video of document.querySelectorAll("video"))video.pause();
    $("plan-title").textContent=selected.name;
    $("plan-cross").textContent=selected.cross;
    $("plan-key").replaceChildren();
    info.textContent="Opening map…";
    svg.replaceChildren();
    modal.showModal();
    tabs.forEach(b=>b.disabled=true);
    try {
      const loaded=await load(id);
      if(!modal.open||opener.dataset.site!==id)return;
      data=loaded;
      previousView=null;resetTurn=null;
      tabs.find(b=>b.dataset.layer==="compact").hidden=!window.compactPlan?.has(id,data.mesh);
      mode="roads";
      const coords=selected.view.split(" ").map(Number);
      width=156;
      center=[coords[0]+coords[2]/2,coords[1]+coords[3]/2];
      position();
      paint();
      tabs.forEach(b=>b.disabled=false);
    } catch(error) {
      info.textContent="The street plan is unavailable. Keep the plans folder beside this page.";
      console.error(error);
    }
  }
  opener.addEventListener("click",open);
  $("plan-close").onclick=()=>modal.close();
  tabs.forEach(b=>b.onclick=()=>{mode=b.dataset.layer;paint();});
  $("plan-plus").onclick=()=>zoom(.65);
  $("plan-minus").onclick=()=>zoom(1/.65);
  $("plan-reset").onclick=fit;
  svg.addEventListener("wheel",e=>{
    e.preventDefault();
    const r=svg.getBoundingClientRect();
    zoom(Math.exp(Math.max(-.5,Math.min(.5,e.deltaY*.003))),(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height);
  },{passive:false});
  svg.addEventListener("pointerdown",e=>{
    if(e.button!==0)return;
    moved=false;
    drag={x:e.clientX,y:e.clientY,center:[...center],id:e.pointerId,el:e.target.closest("[data-at]")};
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener("pointermove",e=>{
    if(!drag||drag.id!==e.pointerId)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!moved&&Math.hypot(dx,dy)<4)return;
    moved=true;
    svg.classList.add("drag");
    center=[drag.center[0]-dx*width/svg.clientWidth,drag.center[1]-dy*width/svg.clientWidth];
    position();
  });
  svg.addEventListener("pointerup",e=>{
    if(!drag||drag.id!==e.pointerId)return;
    if(!moved&&drag.el)inspect(drag.el);
    drag=null;
    svg.classList.remove("drag");
  });
  svg.addEventListener("pointercancel",()=>{drag=null;svg.classList.remove("drag");});
  svg.addEventListener("keydown",e=>{
    if(e.key==="Enter"||e.key===" ") {
      const item=e.target.closest("[data-at]");
      if(item){e.preventDefault();inspect(item);}
    }
  });
  svg.addEventListener("focusin",e=>{
    const item=e.target.closest("[data-at]");
    if(!item||!item.matches(":focus-visible"))return;
    const b=item.getBBox(),mid=[b.x+b.width/2,b.y+b.height/2],v=svg.viewBox.baseVal;
    if(Math.abs(mid[0]-center[0])>width*.43 || Math.abs(mid[1]-center[1])>v.height*.43){center=mid;position();}
  });
  new ResizeObserver(()=>{if(modal.open&&data)position();}).observe(svg);
})();
