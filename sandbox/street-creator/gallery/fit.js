"use strict";
(() => {
  const view = document.getElementById("passage-map");
  const movie = document.getElementById("car-film");
  const seek = document.getElementById("passage-seek");
  const gap = document.getElementById("car-gap");
  const d = window.passage;
  if (!d) { document.getElementById("passage-view").hidden = true; return; }
  const [x,y,w,h] = d.box.split(" ").map(Number);
  if (d.curb_m !== undefined) {
    const cm = m => (m * 100).toFixed(1) + " cm";
    document.getElementById("dim-curb").textContent = d.curb_m.toFixed(2) + " m";
    document.getElementById("dim-gap").textContent = cm(d.nearest_m);
    document.getElementById("dim-edge").textContent = cm(d.edge_m);
    document.getElementById("dim-sweep").textContent = cm(d.gap_m);
  }
  const paints = ["#20534b", "#be451b"];
  view.setAttribute("viewBox", d.box);
  function actor(i) {
    const tail = d.axle - d.length/2, side = d.width/2;
    const box = (a,b,s,t,r,c) => '<rect x="'+a+'" y="'+b+'" width="'+s+'" height="'+t+'" rx="'+r+'" fill="'+c+'"/>';
    // The colored rectangle includes the side mirrors and the test's
    // allowance. Axle and body proportions come from the measured mesh.
    return '<g id="actor-'+i+'">' +
      box(tail-d.over,-d.span/2-d.over,d.length+d.over*2,d.span+d.over*2,0,paints[i]) +
      box(tail,-side,d.length,d.width,.36,"#faf9f4") +
      box(d.axle-1.23,-side+.14,2.46,d.width-.28,.30,paints[i]) +
      box(d.axle-.86,-side+.17,1.48,d.width-.34,.23,"#faf9f4") +
      box(d.wheelbase-.76,-d.span/2,.17,d.span,.05,paints[i]) +
      box(d.wheelbase+.75,-.65,.10,1.3,.04,paints[i]) + "</g>";
  }
  const [k0,k1] = d.kerb;
  const curb = '<path d="M'+ k0 +' L'+k1+'" stroke="#1b302b" stroke-dasharray=".26 .17" stroke-width=".11"/>' +
    d.kerb.map(([a,b])=>'<circle cx="'+a+'" cy="'+b+'" fill="#1b302b" r=".22"/>').join("");
  const scale = '<g transform="translate('+(x+w-6.2)+' '+(y+h-1.1)+')">' +
    '<path fill="none" stroke="#123f34" stroke-width=".14" d="M0 -.4 V0 H5 V-.4"/>' +
    '<text x="2.5" y="-.48" fill="#123f34" text-anchor="middle" font-size="1.17" font-weight="600">5 m</text></g>';
  view.innerHTML =
    '<path fill-rule="evenodd" fill="#fffef9" stroke="#8fa297" stroke-width=".12" d="'+d.asphalt+'"/>' +
    '<path fill-rule="evenodd" fill="#e3e4dd" d="'+d.bars+'"/>' +
    d.sweep.map((s,i)=>'<path d="'+s+'" fill-rule="evenodd" fill="'+paints[i]+'" fill-opacity=".26" stroke="'+paints[i]+'" stroke-width=".055"/>').join("") +
    curb + scale + actor(0) + actor(1);
  const cars = paints.map((_,i)=>document.getElementById("actor-"+i));
  syncPlan(movie, seek, d, "[data-pose]", (k) => {
    const [poses,distance] = d.frames[k];
    poses.forEach(([a,b,t],i) => cars[i].setAttribute("transform","translate("+a+" "+b+") rotate("+t+")"));
    gap.textContent = (distance*100).toFixed(1)+" cm";
    return gap.textContent + " apart";
  });
})();

(() => {
  const d = window.stationPass;
  if (!d) { document.getElementById("station-view").hidden=true; return; }
  const map=document.getElementById("station-map");
  const angle=document.getElementById("bus-steer");
  const seek=document.getElementById("station-seek");
  const rear="#20534b", front="#be451b";
  document.getElementById("bus-length").textContent=d.distance.toFixed(2)+" m";
  document.getElementById("bus-tire").textContent=(100*d.clearance_m.outer_wheels).toFixed(1)+" cm";
  document.getElementById("bus-edge").textContent=(100*d.clearance_m.low_body).toFixed(1)+" cm";
  map.setAttribute("viewBox","-14 -6.1 28 12.2");
  const trace=(i,color,pattern)=>'<path d="M'+d.frames.map(f=>f[i]+','+f[i+1]).join(" ")+
      '" fill="none" stroke="'+color+'" stroke-linecap="round" stroke-width=".12" stroke-dasharray="'+pattern+'"/>';
  function pin(x,color) {
    return '<path stroke="'+color+'" stroke-width=".13" d="M'+x+',-1.20v2.40"/>'+
      '<circle r=".31" fill="'+color+'" stroke="white" stroke-width=".095" cx="'+x+'"/>';
  }
  map.innerHTML='<g id="station-window">'+
      '<path fill-rule="evenodd" fill="#fffef9" stroke="#8fa297" stroke-width=".09" d="'+d.asphalt+'"/>'+
      '<path fill-rule="evenodd" fill="#d4d8cf" d="'+d.paint+'"/>'+
      trace(0,rear,"none")+trace(2,front,".35 .27")+
      '<g id="station-bus"><path d="'+d.hull+'" fill="#326558" fill-opacity=".2"/>'+
      '<path d="'+d.body+'" stroke="#123f34" stroke-width=".11" fill="#faf9f4"/>'+
      '<path d="M9,-.9v1.8M-2.45,-.96v1.92M1,-.87h4.8v1.74H1Z" fill="#dde5d6" stroke="#20534b" stroke-width=".13"/>'+
      '<path d="M8,-.48l.56,.48l-.56,.48" fill="none" stroke="#be451b" stroke-width=".19"/>'+
      pin(0,rear)+pin(d.wheelbase,front)+'</g></g>'+
      '<g transform="translate(8,5.53)" fill="#123f34"><path fill="none" stroke="currentColor" stroke-width=".105" d="M0 -.25V0H5V-.25"/>'+
      '<text x="2.5" y="-.23" text-anchor="middle" font-size=".73" font-weight="600">5 m</text></g>';
  const group=document.getElementById("station-window");
  const bus=document.getElementById("station-bus");
  syncPlan(document.getElementById("bus-film"),seek,d,"[data-bus]",k=>{
    const [x,y,,,yaw,steer,cx,cy]=d.frames[k];
    group.setAttribute("transform","translate("+(-cx)+" "+(-cy)+")");
    bus.setAttribute("transform","translate("+x+" "+y+") rotate("+yaw+")");
    angle.textContent=Math.abs(steer).toFixed(1)+"°"+(Math.abs(steer)<.05?"":steer>0?" left":" right");
    return angle.textContent;
  });
})();

function syncPlan(movie,seek,d,buttons,draw) {
  let last=-1, pending=0;
  seek.max=d.frames.length-1;
  function setFrame(k) {
    k=Math.min(d.frames.length-1,Math.max(0,k));
    if(last===k)return;
    last=k;
    seek.value=k;
    seek.setAttribute("aria-valuetext",(k/d.fps).toFixed(2)+" seconds, "+draw(k));
  }
  function tick() {
    setFrame(Math.floor(movie.currentTime*d.fps+1.e-4));
    if(!movie.paused&&!movie.ended)pending=requestAnimationFrame(tick);
  }
  function jump(k) {
    movie.pause();
    if(!movie.readyState)movie.preload="metadata";
    movie.currentTime=(k+.25)/d.fps;
    setFrame(k);
  }
  movie.addEventListener("play",()=>{cancelAnimationFrame(pending);tick();});
  movie.addEventListener("pause",()=>{cancelAnimationFrame(pending);tick();});
  movie.addEventListener("seeked",()=>{if(movie.paused)tick();});
  seek.addEventListener("input",()=>jump(Number(seek.value)));
  document.querySelectorAll(buttons).forEach(b=>{
    const k=b.dataset.pose||b.dataset.bus;
    b.onclick=()=>jump(Object.hasOwn(d,k)?d[k]:Number(k));
  });
  setFrame(0);
}
