const $=id=>document.getElementById(id);
const all=q=>[...document.querySelectorAll(q)];
const problems=[];
const check=(pass,label)=>{if(!pass)problems.push(label);};
const next=ms=>new Promise(ok=>setTimeout(ok,ms));
const until=async (condition,label,limit=4000)=>{
  const start=Date.now();
  while(!condition()&&Date.now()-start<limit)await next(25);
  check(condition(),label);
};
const rows=[];
const geometry=()=>[innerWidth,innerHeight, document.documentElement.scrollWidth];
const current=()=>({pass:problems.length===0&&!window.testErrors.length,mode,errors:problems,pageErrors:window.testErrors,size:geometry(),rows});
const full=mode==="all", quick=mode==="quick", graph=mode.startsWith("map"), play=mode==="play";
const movie=$("movie");
const choose=async(i)=>{
  const p=walks[i];
  if($("see-plan").dataset.site!==p.id)all(".choice")[i].click();
  check($("title").textContent===p.name && $("number").textContent===p.number, "selection "+p.id);
  check($("drawing").getAttribute("viewBox")===p.view && $("drawing").querySelectorAll("path").length>1,"map "+p.id);
  check($("file").getAttribute("href")=== "media/"+p.id+".mp4","file "+p.id);
  if(full){
    await until(()=>movie.readyState>=1||Boolean(movie.error),"source "+p.id);
    check(!movie.error &&movie.videoWidth===1920&&movie.videoHeight===1080&&Math.abs(movie.duration-60)<.04,"media "+p.id+" "+movie.duration);
    movie.pause();
    check(!$("dimensions").hidden && $("entry-count").textContent===String(p.checked.doors),"entries "+p.id);
    for(const key of ["walk","ramp"]){
      $("inspect-"+key).click();
      await until(()=>!movie.seeking,"inspect-"+key+" "+p.id);
      check(Math.abs(movie.currentTime-(p.checked[key][1]-1)/30)<.02,"wrong frame "+p.id+" "+key);
    }
    for(const key of ["entry","exit"]){
      document.querySelector('[data-time="'+key+'"]').click();
      await until(()=>!movie.seeking && !movie.paused,"seek "+p.id+" "+key);
      check(Math.abs(movie.currentTime-p[key])<1,"step "+p.id+" "+key);
      movie.pause();
    }
  }
};
const map=async(i,layer=null)=>{
  const p=walks[i];await choose(i);
  $("see-plan").click();
  await until(()=>$("street-plan").open&&document.querySelector("[data-layer=roads]").disabled===false,"open "+p.id);
  const data=window.streetPlans[p.id];check(Boolean(data),"local file "+p.id);
  if(!data)return;
  const tabs=all("[data-layer]").filter(b=>!b.hidden);
  if(full)check((tabs.length===4)===(i===2||(i===4&&!location.pathname.includes('/street-creator/'))),"turn layer "+p.id);
  const counts={};
  for(const tab of tabs){
    const key=tab.dataset.layer;if(layer&&key!==layer)continue;
    tab.click();
    check(tab.getAttribute("aria-pressed")==="true","pressed "+key);
    const group=$("plan-map");
    check(group.viewBox.baseVal.width>0 && group.viewBox.baseVal.height>0,"sized "+p.id);
    const fit=group.viewBox.baseVal.width;
    $("plan-plus").click();
    check(group.viewBox.baseVal.width<fit || fit<=18.01,"+ zoom "+key);
    $("plan-minus").click();
    if(key!=="compact"){
      let items=all("#plan-map [data-at]");
      counts[key]=items.length;
      check(items.length===data[key].length && items.length>0,"drawn "+p.id+key);
      if(items[0]){
        items[0].dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
        check(items[0].classList.contains("chosen")&&$("plan-info").textContent.length>12,"inspect "+p.id+key);
      }
      if(full) $("plan-reset").click();
      if(full && key==="signs")check(data[key].length===p.checked.posts,"post counts "+p.id+" "+data[key].length+"/"+p.checked.posts);
    }else{
      const input=$("plan-info").querySelector("input[type=range]");
      check(!!input,"turn slider "+p.id);
      if(input){
        input.value=String(Math.floor(Number(input.max)/2));
        input.dispatchEvent(new Event("input",{bubbles:true}));
        $("plan-reset").click();
        counts.turns=$("plan-info").textContent.slice(0,75);
      }
    }
    check($("street-plan").scrollWidth<=$("street-plan").clientWidth+2,"plan overflow "+p.id+" "+key);
  }
  rows.push([p.id,counts]);
  if(!layer)$("plan-close").click();
};
check(window.walks?.length===6 && all(".choice").length===6,"walk count");
check(innerWidth+1>=document.documentElement.scrollWidth,"horizontal page overflow");
if(full||quick){
  for(let i=0;i<6;i++)await map(i);
  check(all("#topics button").length===6,"topic count");
  for (const [i,button] of all(".choice").entries()){
    button.click(); movie.pause();$("see-fit").click();
    await until(()=>$("large").complete,"fit "+i);
    check($("zoom").open&&$("large").naturalWidth>=1200&&$("large").alt.startsWith(walks[i].name),"Vehicle "+i);
    $("dismiss").click();
  }
  for(const [i,button] of all("#topics button").entries()){
    button.click();
    check($("show-cars").hidden===(i>1),"cars button "+i);
    const seatAvailable = !["Fulton","Powell"].includes(button.textContent);
    check($("stand").hidden!==seatAvailable,"eye level button "+i);
    if(seatAvailable) {
      const before=$("after").src;
      $("stand").click();
      await until(()=>$("after").complete,"eye level "+i);
      check($("after").naturalWidth===1920&&$("after").src.endsWith("-standing.jpg")&&$("slider").disabled&&getComputedStyle($("before")).display==="none","standing image "+i);
      $("stand").click();
      check(!$("slider").disabled&&$("after").src===before&&getComputedStyle($("before")).display!=="none","matched mode "+i);
    }
    if(full){
      for(const key of ["before","after"]){
        await until(() => $(key).complete,"image "+i);
        check($(key).naturalWidth>1000,"comparison source "+i);
      }
      if(i<=1){
        $("show-cars").click();await until(()=>$("after").complete,"cars");
        check($("after").src.endsWith(i===0?"matched-cars.jpg":"stone-fit.jpg")&&$("after").naturalWidth===1920,"matched");
        $("show-cars").click();
      }
    }
    $("slider").value="64";$("slider").dispatchEvent(new Event("input"));
    check($("pair").style.getPropertyValue("--cut")==="64%","slider");
  }
  all("#topics button")[0].click();
  if(full){
    for(const b of all(".photo")){
      b.click(); await until(()=>$("large").complete,"dialog photo");
      check($("zoom").open&&$("large").naturalWidth>=1200,b.textContent.slice(0,28));
      $("dismiss").click();
    }
    for(const [name,key,id,frames] of [["car","passage","pose",301],["bus","station","bus",450]]){
      const clip=$(name+"-film"),slider=$(key+"-seek");clip.preload="metadata";
      await until(()=>clip.readyState>=1||Boolean(clip.error),"metadata "+name);
      check(!clip.error&&clip.videoWidth===1920&&clip.videoHeight===1080&&Math.abs(clip.duration-frames/30)<.03,"vehicle "+name);
      check(Number(slider.max)===frames-1, "frames "+name);
      for(const b of all("[data-"+id+"]")){
        b.click();await until(()=>!clip.seeking,"jump "+name);
        let value=b.dataset[id];let index=(key==="station"?window.stationPass:window.passage)[value]??Number(value);
        check(Math.abs(clip.currentTime*30-index)<1&&Number(slider.value)===index,"vehicle jump "+name+" "+value);
      }
      slider.value="42";slider.dispatchEvent(new Event("input"));await until(()=>!clip.seeking,"manual "+name);
      check(Math.abs(clip.currentTime*30-42)<1,"vehicle manual "+name);
    }
    $("all").click();await until(()=>!movie.paused,"play all");
    for(let i=0;i<6;i++){
      check($("see-plan").dataset.site===walks[i].id,"sequence "+i);
      await until(()=>movie.readyState>=2 && !movie.paused,"playback "+i);
      movie.currentTime=59.88;
      await until(()=>i===5?$("all").getAttribute("aria-pressed")==="false":$("see-plan").dataset.site===walks[i+1].id,"auto next "+i);
    }
  }
  await choose(0);movie.pause();window.scrollTo(0,0);
}else if(graph){
  const [,n,k]=mode.split("_");await map(Number(n)-1,k);
}else if(mode==="scale"||mode==="plate"){
  if(mode==="plate"){
    document.querySelector("main").style.width="94%";
    $("scale").style.width="100%";
    document.querySelector("main").style.maxWidth="unset";
    for(const title of all("#inspections strong")) title.lastChild.textContent=title.lastChild.textContent.replace(" ↗","");
    for(const img of all("#inspections img")){
      img.src=img.src.replace("-thumb.jpg",".jpg");
      img.loading="eager";
    }
  }
  $("scale").scrollIntoView();
  const images=all("#inspections img");
  check(images.length===6,"six vehicle inspections");
  for(const [i,img] of images.entries()){
    img.loading="eager";
    await until(()=>img.complete && img.naturalWidth>=550,"car "+i);
  }
  rows.push(["bottom",$("inspections").getBoundingClientRect().bottom, $("scale").getBoundingClientRect().bottom]);
  await next(300);
}else if(mode==="compare"){
  $("compare").scrollIntoView();$("show-cars").click();
}else if(mode==="demo"){
  $("pass").scrollIntoView();
}else if(play){
  $("start").click();
  await until(()=>movie.currentTime>.06,"playback");
  movie.pause();rows.push([movie.videoWidth,movie.videoHeight,movie.duration,movie.currentTime]);
}else if(mode==="home"){window.scrollTo(0,0);}
return JSON.stringify(current());
