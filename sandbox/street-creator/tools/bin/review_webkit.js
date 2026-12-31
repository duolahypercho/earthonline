const $=id=>document.getElementById(id),all=q=>[...document.querySelectorAll(q)];
const errors=[],rows=[];
const wait=(ms)=>new Promise(ok=>setTimeout(ok,ms));
const check=(c,msg)=>{if(!c)errors.push(msg);};
const until=async (condition,label)=>{let steps=0;while(!condition()&&steps++<150)await wait(35);check(condition(),label);};
const ready=()=>$("item").dataset.key&&$("item").getAttribute("aria-busy")==="false";
await until(ready,"load review");
const record=()=>{rows.push([$("entries").childElementCount,$("problem").textContent,$("region").childElementCount,$("item").dataset.key]);check($("region").childElementCount>3,"missing map");};
if(ready())record();
if (mode==="all" && ready()){
  const r=window.streetReview;
  for(const [site,props]of Object.entries(r.sites)){
    $("area").value=site;$("area").onchange();
    await until(ready,"tile "+site);
    check($("entries").childElementCount===r.counts.site[site],"count "+site);
    check($("site").textContent.includes(props.name),"name "+site);
    record();
  }
  $("clear").click();
  const target=r.issues.find(f=>["lane_count_conflict","count_reconciled"].includes(f.kind))||r.issues.find(f=>f.ways.length&&f.ways[0].length>=9);
  $("query").value=target.ways[0];$("query").oninput();
  await until(()=>$("item").dataset.key===target.id&&ready(),"find way");
  check($("raw").textContent.includes(target.ways[0]),"source");
  const vb=$("region").getAttribute("viewBox");$("extent").click();check(vb!==$("region").getAttribute("viewBox"),"zoom");
  $("query").value="nonsense-123xx";$("query").oninput();check(!$("empty").hidden&&$("item").hidden,"empty");
  $("clear").click();await until(ready,"clear");
  const id=$("item").dataset.key;
  $("note").value="Unit test";$("note").oninput();$("status").value="active";$("status").onchange();
  $("next").click();await until(()=>ready()&&$("item").dataset.key!==id,"next");
  $("previous").click();await until(()=>ready()&&$("item").dataset.key===id,"previous");
  check($("note").value==="Unit test"&&$("status").value==="active","state");
  $("note").value="";$("note").oninput();$("status").value="todo";$("status").onchange();
  $("count-strip").children[1].click();
  check($("entries").childElementCount===(r.counts.severity.conflict||0),"filter");
  $("clear").click();await until(ready,"restore");
  window.scrollTo(0,0);
}
if(mode==="roundtrip"&&ready()){
  const list=window.streetReview.issues;
  const current=list.find(f=>f.id===$("item").dataset.key);
  const example='Curb check <img src=nothing onerror="window.badNote=1"> / 路缘';
  const note={id:current.id,version:current.version,note:example,status:"active"};
  const stale={...note,version:"older-source",status:"done",note:"Prior survey"};
  const loadNotes=async raw=>{
    const file=new File([raw],"review.json",{type:"application/json"});
    await $("sourcefile").onchange({target:{files:[file]}});
  };
  await loadNotes(JSON.stringify({version:1,notes:[note,stale]}));
  await until(ready,"status after import");
  check($("note").value===example&&$("status").value==="active"&&!window.badNote,"safe literal notes");
  check($("notice").textContent.includes("1 kept"),"stale annotation");
  const click=HTMLAnchorElement.prototype.click,create=URL.createObjectURL;
  let blob,fileName;
  HTMLAnchorElement.prototype.click=function(){fileName=this.download;};
  URL.createObjectURL=(f)=>{blob=f;return create.call(URL,f);};
  try{await $("save").onclick();}finally{HTMLAnchorElement.prototype.click=click;URL.createObjectURL=create;}
  check(blob&&fileName==="street-review.json","download");
  const raw=await blob.text(), obj=JSON.parse(raw);
  check(obj.version===1&&obj.notes.length===2&&obj.notes.some(n=>n.note==="Prior survey"),"older notes retained");
  check(obj.issues.length===Object.values(window.streetReview.occurrences).flat().length,"source occurrence count");
  const active=obj.issues.find(f=>f.id===current.id);
  check(active.status==="active"&&active.source_ways&&active.evidence,"source record");
  $("note").value="";$("note").oninput();$("status").value="todo";$("status").onchange();
  await loadNotes(raw);await until(ready,"round-trip reimport");
  check($("note").value===example&&$("status").value==="active","round-trip");
  const broken=JSON.stringify({version:1,notes:[{...note,status:"done"},{...note,status:["done"]}]});
  await loadNotes(broken);
  check($("notice").textContent.includes("Invalid note")&&$("status").value==="active","reject malformed records atomically");
  $("area").value=current.site;$("area").onchange();
  const other=list.find(f=>f.site!==current.site);
  location.hash=other.id;
  await until(()=>ready()&&$("item").dataset.key===other.id,"hash outside filter");
  check($("area").value===""&&$("item-"+other.id).getAttribute("aria-current")==="true","external link opens filtered entry");
  record();
  $("query").value="zz-does-not-exist";$("query").oninput();
  check($("item").hidden&&$("previous").disabled&&$("next").disabled&&!$("item").dataset.key,"empty state");
  $("clear").click();await until(ready,"recover");
}
if(mode==="evidence"){
  const data=window.streetReview;
  const paper=data.issues.find(i=>i.kind==="way_class"&&i.ways.includes("417092428"));
  check(!!paper,"missing historical flag");
  if(paper){
    $("query").value=paper.ways[0];$("query").oninput();
    await until(()=>ready()&&$("item").dataset.key===paper.id,"historical case");
    check(!$("dated").hidden&&$("dated").textContent.includes("south bore"),"dated facts");
    check(all("#dated a").length>=2&&all("#dated a").every(a=>a.href.startsWith("https://")&&a.target==="_blank"),"official links");
    check($("raw").textContent.includes("construction")&&$("raw").textContent.includes("evidence_sha256"),"receipt");
    $("dated").scrollIntoView({block:"center"});
    record();
  }
}
if(mode==="item"){$("item").scrollIntoView({block:"start"});}
await wait(175);
check(document.documentElement.scrollWidth<=innerWidth+1,"overflow");
return JSON.stringify({pass:!errors.length&&!window.testErrors.length,errors,pageErrors:window.testErrors,rows,mode,size:[innerWidth,innerHeight,document.documentElement.scrollWidth]});
