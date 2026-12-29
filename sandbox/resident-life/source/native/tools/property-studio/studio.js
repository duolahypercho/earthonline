(() => {
'use strict';
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent);
const keys=['building','level','room','object','part'], fields=['residents','workers','allow'];
const local=location.protocol==='http:' && location.hostname==='127.0.0.1';
const scope=data.scope, roster=data.actors, actors=new Map(roster.map(a=>[a.resident,a]));
const addresses=new Map(), sites=new Map(), names=new Map();
const fileName=['earth.property.v2',scope.map,scope.world,scope.seed].join('.');
const revisionKey=()=>fileName+'.'+(serverRevision??'offline');
const pickupFields=['mass','hands','grip-x','grip-y','grip-z'];
const clone=v=>JSON.parse(JSON.stringify(v)), code=a=>JSON.stringify(keys.map(k=>a[k]??null));
const actionNames={enter:'Enter',sit:'Sit',sleep:'Sleep',work:'Work',eat:'Eat',open:'Open',use:'Use',place:'Set down',pay:'Pay',grab:'Grab'};
const tidy=x=>String(x||'').replaceAll('_',' ').replaceAll('-',' ').replace(/\b\w/g,c=>c.toUpperCase());
const trimId=s=>s.replace(/^sf-building-/,'');
const floorName=v=>v===0?'Ground floor':v<0?'Basement '+(-v):'Level '+v;
function el(t,s,c){const a=document.createElement(t);if(s!=null)a.textContent=s;if(c)a.className=c;return a}
function button(text,click){let b=el('button',text);b.type='button';b.onclick=click;return b}
function option(e,k,label){e.add(new Option(label,String(k)))}
function options(e,all,current){e.replaceChildren();for(const [v,label]of all)option(e,v,label);e.value=current??''}
function who(p){if(!p)return '';return 'resident'in p?'resident:'+p.resident:'household:'+p.household}
function principal(value){let [type,id]=value.split(':');return {[type]:Number(id)}}
function matches(p,actor){return !!p && (p.resident===actor.resident || p.household===actor.household)}
function expect(n){const witness={kind:n.kind};if(n.asset!=null)witness.asset=n.asset;if(n.plan!=null)witness.plan=n.plan;return witness}
function prefix(a,n){return Object.fromEntries(keys.slice(0,n).filter(k=>a[k]!=null).map(k=>[k,a[k]]))}
function depth(a){return keys.filter(k=>a[k]!=null).length}
function sourceName(n){let a=n.at;
 if(a.part!=null)return n.name||tidy(a.part);
 if(a.object!=null)return tidy(a.object);
 if(a.room!=null)return n.kind==='storey_coverage'?n.name:tidy(n.name||a.room);
 if(a.level!=null)return floorName(a.level);
 return sites.get(a.building)?.name||n.name;
}
const afford=n=>n.at.object==null?['enter']:n.at.part!=null?['open','use']:['sit','sleep','work','eat','open','use','place','pay','grab'];
for (const site of data.buildings) {
 sites.set(site.id,site);
 for(const n of site.nodes){if(addresses.has(code(n.at)))throw Error('Duplicate inventory record');addresses.set(code(n.at),n)}
}
for(const a of roster) names.set('resident:'+a.resident,'Resident '+a.resident);
for(const a of roster) names.set('household:'+a.household,'Household '+a.household);
function describe(node){const a=node.at, segs=[sites.get(a.building).name];if(a.level!=null)segs.push(floorName(a.level));if(a.room!=null)segs.push(tidy(a.room));if(a.object!=null)segs.push(tidy(a.object));if(a.part!=null)segs.push(tidy(a.part));return segs.join(' / ')}
function fail(message){throw Error(message)}
function ok(value,message){if(!value)fail(message)}
function shape(o,allowed){ok(o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).every(k=>allowed.includes(k)),'Unknown field in tag file.')}
function party(p){shape(p,['resident','household']);ok(Object.keys(p).length===1&&Number.isInteger(Object.values(p)[0])&&names.has(who(p)),'Unknown resident or household.')}
function validatePickup(pickup){
 ok(pickup,'Add a mass, hand count and grip point.');shape(pickup,['hands','mass_kg','grip_m']);
 const {hands,mass_kg,grip_m}=pickup;
 ok(Number.isFinite(mass_kg)&&mass_kg>=.001&&mass_kg<=200,'Enter a mass between 0.001 and 200 kg.');
 ok([1,2].includes(hands),'Choose one or two hands.');
 ok(Array.isArray(grip_m)&&grip_m.length===3&&grip_m.every(x=>Number.isFinite(x)&&Math.abs(x)<=10),'Enter X, Y and Z grip coordinates between −10 and 10 metres.');
}
function validateRoster(list){
 const rosterError='The resident or household roster has changed. Check assignments against the current save.';
 ok(Array.isArray(list)&&list.length===roster.length&&roster.length===actors.size&&actors.size>0,rosterError);
 const seen=new Set();
 for(const a of list){
  shape(a,['resident','household']);
  ok(Number.isInteger(a.resident)&&Number.isInteger(a.household)&&actors.get(a.resident)?.household===a.household&&!seen.has(a.resident),rosterError);
  seen.add(a.resident);
 }
}
function validate(doc){
 shape(doc,['version','scope','actors','tags']);shape(doc.scope,['map','world','seed']);
 ok(doc.version===1&&['map','world','seed'].every(k=>doc.scope[k]===scope[k]),'This file belongs to a different map, save or population.');
 validateRoster(doc.actors);
 ok(Array.isArray(doc.tags)&&doc.tags.length<=addresses.size,'Invalid tag list.');
 const visited=new Set();
 for(const t of doc.tags){
  shape(t,['at','expect','category','access','owner','residents','workers','allow','actions','pickup']);shape(t.at,keys);
  const id=code(t.at),node=addresses.get(id);
  ok(node&&keys.every(k=>t.at[k]===node.at[k]),'Target is missing from this inventory.');
  ok(!visited.has(id),'Two rules target the same item.');visited.add(id);
  shape(t.expect,['kind','asset','plan']);
  ok(['kind','asset','plan'].every(k=>(t.expect[k]??null)===(node[k]??null)),'The plan, role or asset changed.');
  if(t.category!==undefined)ok(typeof t.category==='string'&&t.category.trim()===t.category&&t.category.length>0&&new TextEncoder().encode(t.category).length<=80&&!/[\x00-\x1f\x7f]/.test(t.category)&&!['.','..'].includes(t.category),'Use a short category name.');
  if(t.owner!=null)party(t.owner);
  ok(['inherit','private','public','locked'].includes(t.access??'inherit'),'Unknown access type.');
  for(const key of fields){
   const entries=t[key]??[];ok(Array.isArray(entries),'Invalid access list.');
   if(key!=='allow')ok(node.at.object==null||!entries.length,'Home and work assignments belong to places.');
   for(const item of entries)if(key==='workers')ok(actors.has(item),'Worker is absent from the roster.');else party(item);
   ok(new Set(entries.map(p=>key==='workers'?p:who(p))).size===entries.length,'A person is listed twice.');
  }
  const actions=t.actions??node.possible;
  ok(Array.isArray(actions)&&new Set(actions).size===actions.length&&actions.every(a=>afford(node).includes(a)),'Invalid action for this target.');
  if(actions.includes('grab'))validatePickup(t.pickup);
  else ok(t.pickup==null,'Pickup data needs the Grab action.');
 }
 return doc;
}
let doc, current, grants, saved, undo=[], readError='';
try{doc=validate(data.document)}catch(error){
 $('description').textContent='This inventory cannot be edited. '+error.message;
 document.querySelector('.workspace').hidden=true;
 document.querySelector('.toolbar').hidden=true;
 return;
}
 $('hands').prepend(new Option('Choose',''));
let serverRevision=data.revision??null;
const edits=new Map();
const discard=button('Discard edits',()=>{
 edits.delete(code(current.at));drawSaved();drawControls();storeEdits();
 status('draft','Restored the saved settings for this target.');
});
discard.dataset.testid='discard';
$('remove').after(discard);
const recovery=el('div',null,'note');
$('status').after(recovery);
function status(flag,s){$('status').dataset.state=flag;$('status').textContent=s}
function savedIndex(){saved=new Map(doc.tags.map(t=>[code(t.at),t]))}
function storeEdits(){
 try{
  if(edits.size)sessionStorage.setItem(revisionKey(),JSON.stringify({actors:doc.actors,edits:[...edits]}));
  else sessionStorage.removeItem(revisionKey());
  return true;
 }catch{return false}
}
function persist(state,message){
 let stored=false;try{localStorage.setItem(revisionKey(),JSON.stringify(doc));stored=true}catch{}
 status(stored?state:'error',stored?message:'Browser storage is unavailable. Your changes are in this tab. Export JSON before leaving.');
}
function setDoc(next,state,message){
 validate(next);undo.push(doc);if(undo.length>60)undo.shift();doc=next;
 edits.delete(code(current.at));storeEdits();savedIndex();drawSaved();drawControls();persist(state,message);
}
function rule(){
 let t={at:current.at,expect:expect(current),access:$('access').value};
 const cat=$('category').value.trim();if(cat)t.category=cat;
 if($('owner').value)t.owner=principal($('owner').value);
 for(const k of fields)if(grants[k].length)t[k]=grants[k].map(p=>k==='workers'?Number(p.split(':')[1]):principal(p));
 t.actions=afford(current).filter(a=>$('action-'+a)?.checked);
 if(t.actions.includes('grab')){
  const number=id=>{let raw=$(id).value.trim();return raw===''?NaN:Number(raw)};
  t.pickup={mass_kg:number('mass'),hands:number('hands'),grip_m:['x','y','z'].map(k=>number('grip-'+k))};
 }
 return t;
}
function markEdit(){
 const id=code(current.at), first=!edits.has(id);
 const edit={
  access:$('access').value,owner:$('owner').value,category:$('category').value,
  grants:clone(grants),actions:afford(current).filter(a=>$('action-'+a).checked),
  pickup:pickupFields.map(key=>$(key).value)
 };
 edits.set(id,edit);
 if(first)drawSaved();
 discard.hidden=false;$('edited').textContent='Unsaved';
 if(storeEdits())status('draft','Save this tag to include it in exports and sandbox saves.');
 else status('error','This edit is in memory. Save the tag before closing this tab.');
 preview();
}
function preview(){
 const actor=actors.get(Number($('actor').value)), action=$('check-action').value;
 if(!current||!actor||!action)return;
 const pending=rule(),at=current.at;
 let decision=true, reason='The draft permits this action. Reach and physical contact remain unverified.';
 const deny=why=>{decision=false;reason=why};
 for(let n=depth(at);n>0;n--){
  const a=prefix(at,n), id=code(a), node=addresses.get(id);
  const t=id===code(at)?pending:saved.get(id);
  if(n<depth(at)&&a.object==null&&(!node.possible.includes('enter')||t?.actions&&!t.actions.includes('enter'))){
   deny('Entry is unavailable at '+sourceName(node)+'.');break;
  }
  if(t?.access==='locked'){deny(sourceName(node)+' is locked.');break}
  if(t?.access==='private'&&!matches(t.owner,actor)&&!t.residents?.some(p=>matches(p,actor))&&!t.allow?.some(p=>matches(p,actor))&&!t.workers?.includes(actor.resident)){
   deny('No permission at '+sourceName(node)+'.');break;
  }
 }
 if(decision&& !pending.actions.includes(action))deny('This tag does not enable '+actionNames[action].toLowerCase()+'.');
 if(decision&&action==='grab')try{validatePickup(pending.pickup)}catch(e){deny(e.message)}
 if(decision&&!current.possible.includes(action))deny(action==='grab'?'The source has no verified pickup mechanism. A draft cannot move a fixed mesh.':'The inventory has no matching action. The proposal stays inactive.');
 if(decision&&action==='grab'&&pending.owner&&!matches(pending.owner,actor)&&!pending.allow?.some(p=>matches(p,actor)))deny('The owner has not allowed this pickup.');
 const area=$('decision');area.dataset.allowed=String(decision);
 area.replaceChildren(el('strong',(decision?'Allowed by draft':'Blocked in preview')+' · Resident '+actor.resident+' · '+actionNames[action]),document.createTextNode(reason));
}
function drawGrants(){
 const host=$('grants');host.replaceChildren();
 for(const [k,title]of [['residents','Lives here · proposed'],['workers','Works here · proposed'],['allow','Also allowed']]){
  if(k!=='allow'&&current.at.object!=null)continue;
  const box=el('div'),label=el('label',title),list=el('div',null,'chips'),select=el('select');
  select.id=k;select.dataset.testid=k;
  const people=[...names].filter(([p])=>(k!=='workers'||p.startsWith('resident:'))&&!grants[k].includes(p));
  options(select,[['',k==='workers'?'Add a resident':'Add a resident or household'],...people],'');
  select.onchange=()=>{
   if(!select.value)return;
   grants[k].push(select.value);
   if($('access').value==='inherit'&&k==='residents')$('access').value='private';
   drawGrants();syncHelp();markEdit();
  };
  for(const p of grants[k]){
   const b=button(names.get(p)+' ×',()=>{grants[k]=grants[k].filter(id=>id!==p);drawGrants();markEdit()});
   b.setAttribute('aria-label','Remove '+names.get(p)+' from '+title);
   list.append(b);
  }
  label.append(select);box.append(label,list);host.append(box);
 }
}
function syncHelp(){
 const a=$('access').value;$('policy-help').textContent={
 private:'The draft limits access to the listed owner, proposed residents, workers and invited people.',
 inherit:'Uses the access rules of the surrounding spaces.',
 public:'The draft allows public access here. A private floor or room still controls entry.',
 locked:'Everyone is blocked at this boundary, including the owner.'}[a];
 const grab=$('action-grab')?.checked;$('portable').hidden=!grab;
 $('carry-note').textContent=current.possible.includes('grab')?
  'The scene also checks the real grip and carrying capacity.':'Pickup proposal only. The source model has no portable binding yet.';
 const list=current.possible.map(a=>actionNames[a]).join(', ');
 $('action-help').textContent=(list?'Source actions include '+list+'.':'No action is verified in the source.')+
  (afford(current).some(a=>!current.possible.includes(a))?' Dashed options are proposals until the game supplies a matching physical action.':'');
}
function drawControls(){
 const id=code(current.at), t=saved.get(id), edit=edits.get(id);
 discard.hidden=!edit;
 $('edited').textContent=edit?'Unsaved':t?'Saved':'';
 $('access').value=edit?.access??t?.access??'inherit';$('owner').value=edit?.owner??who(t?.owner);
 $('category').value=edit?.category??t?.category??'';
 $('category').placeholder=current.asset?.startsWith('items/')?tidy(current.asset.split('/').pop()):tidy(current.kind);
 grants=edit?clone(edit.grants):Object.fromEntries(fields.map(k=>[k,(t?.[k]||[]).map(p=>k==='workers'?'resident:'+p:who(p))]));
 drawGrants();
 const choices=afford(current), allowed=edit?.actions??t?.actions??current.possible.filter(a=>a!=='grab');
 const check=$('check-action');
 options(check,choices.map(a=>[a,actionNames[a]]),allowed[0]||current.possible[0]||choices[0]);
 $('actions').replaceChildren();
 for(const a of choices){
  const wrap=el('label',null,'choice'+(current.possible.includes(a)?'':' proposal'));
  const cb=document.createElement('input');cb.type='checkbox';cb.id='action-'+a;cb.dataset.testid=cb.id;
  cb.checked=allowed.includes(a);
  cb.addEventListener('change',()=>{check.value=a;syncHelp();markEdit()});
  wrap.append(cb,document.createTextNode(actionNames[a]));$('actions').append(wrap);
 }
 $('hands').value=t?.pickup?.hands??'';$('mass').value=t?.pickup?.mass_kg??'';
 for(const [i,name]of ['x','y','z'].entries())$('grip-'+name).value=t?.pickup?.grip_m[i]??'';
 if(edit)pickupFields.forEach((key,index)=>$(key).value=edit.pickup[index]);
 $('remove').disabled=!t;
 syncHelp();preview();
}
// Symbols classify inventory anchors. They stay a constant size on screen
// as the plan zooms and never represent the outline or scale of an object.
const symbols={
 Bed:'M1 2V14M15 7V14M1 11H15M2 7H14V11H2ZM2 7V4H6V7',
 Seat:'M4 2H12V8H4ZM2 8H14V11H2ZM4 11V15M12 11V15',
 Table:'M1 5H15V8H1ZM3 8V14M13 8V14',
 Lamp:'M5 2H11L14 8H2ZM8 8V14M5 14H11',
 Plant:'M5 9H11L10 14H6ZM8 9V4M8 7Q2 7 2 2Q8 2 8 7M8 8Q14 8 14 3Q8 3 8 8',
 Bath:'M1 7H15M2 7L3 11Q3 13 6 13H10Q13 13 13 11L14 7M4 7V3H7V5',
 Storage:'M3 2H13V14H3ZM3 8H13M7 5H9M7 11H9',
 Door:'M3 14V2H13V14M5 14V4H11V14M8 9H9',
 Appliance:'M3 2H13V14H3ZM3 6H13M6 4H7M6 9V11',
 Item:'M8 2L14 8L8 14L2 8Z'
};
function symbolFor(node){
 const kind=node.kind.toLowerCase();
 if(kind==='bed'||node.possible.includes('sleep'))return 'Bed';
 if(kind==='seat'||node.possible.includes('sit'))return 'Seat';
 if(kind==='table'||kind==='desk')return 'Table';
 if(kind==='door')return 'Door';
 if(kind==='appliance')return 'Appliance';
 const words=(node.at.object+' '+(node.asset||'')).toLowerCase().split(/[^a-z]+/);
 const has=(...terms)=>terms.some(term=>words.includes(term));
 if(has('bed','bunk'))return 'Bed';
 if(has('seat','chair','stool','bench','sofa'))return 'Seat';
 if(has('table','desk','counter','bar'))return 'Table';
 if(has('plant','tree'))return 'Plant';
 if(has('lamp','lamps','pendant','pendants','light'))return 'Lamp';
 if(has('bathtub','basin','washstand','sink'))return 'Bath';
 if(has('shelf','shelves','cabinet','cabinets','bookcase','rack'))return 'Storage';
 if(has('door'))return 'Door';
 return 'Item';
}
function icon(kind){
 const path=document.createElementNS('http://www.w3.org/2000/svg','path');
 path.setAttribute('d',symbols[kind]);
 path.setAttribute('class','item-symbol');
 return path;
}
function decoratePlan(building,level){
 const host=$('plan'), svg=host.querySelector('svg');
 if(!svg)return;
 const anchors=new Map();
 for(const p of building.geometry.placements||[]){
  if(p.level!==level||!['room','threshold'].includes(p.binding)||!p.at)continue;
  const node=addresses.get(code({building:building.id,level,room:p.room,object:p.id}));
  const point='translate('+p.at[0]+' '+(-p.at[1])+')';
  if(node){
   if(!anchors.has(point))anchors.set(point,[]);
   anchors.get(point).push(node);
  }
 }
 const entries=[], legend=new Set(), icons=[];
 for(const marker of svg.querySelectorAll('g[role=button][transform]')){
  const nodes=anchors.get(marker.getAttribute('transform'));
  if(!nodes)continue;
  entries.push(...nodes);
  const node=nodes[0];
  // Keep the plan's count and disambiguation menu on shared anchors.
  if(marker.querySelector('text'))continue;
  const dot=marker.querySelector('circle[stroke]');
  if(!dot)continue;
  const kind=symbolFor(node), glyph=icon(kind);
  marker.dataset.anchorKind=kind;
  marker.dataset.anchorObject=node.at.object;
  legend.add(kind);
  dot.classList.add('anchor-dot');
  marker.append(glyph);
  const [x,y]=marker.getAttribute('transform').slice(10,-1).split(' ').map(Number);
  icons.push({marker,dot,glyph,x,y});
 }
 if(!entries.length)return;
 const layout=()=>{
  for(const {marker,dot,glyph,x,y} of icons){
   const selected=marker.getAttribute('aria-pressed')==='true';
   const px=Number(dot.getAttribute('r'))/(selected?9:4.5);
   // Keep nearby anchors individually visible rather than moving them.
   const compact=!selected&&icons.some(other=>other.marker!==marker&&Math.hypot(other.x-x,other.y-y)<18*px);
   marker.classList.toggle('compact-anchor',compact);
   const scale=px*(selected?1.3:1);
   glyph.setAttribute('transform','scale('+scale+') translate(-8 -8)');
  }
 };
 layout();
 const observer=new MutationObserver(layout);
 observer.observe(svg,{attributes:true,subtree:true,attributeFilter:['r','viewBox']});
 const caption=svg.nextElementSibling;
 const guide=el('div',null,'anchor-key');
 for(const kind of legend){
  const label=el('span',kind);
  const symbol=document.createElementNS('http://www.w3.org/2000/svg','svg');
  symbol.setAttribute('viewBox','0 0 16 16');
  symbol.setAttribute('aria-hidden','true');
  symbol.append(icon(kind));
  label.prepend(symbol);
  guide.append(label);
 }
 if(legend.size)caption.prepend(guide);
 const menu=el('select');
 menu.setAttribute('aria-label','Find an item on this floor');
 menu.dataset.testid='floor-item';
 entries.sort((a,b)=>sourceName(a).localeCompare(sourceName(b)));
 const selected=depth(current.at)>=4?code(prefix(current.at,4)):'';
 options(menu,[['','Find an item on this floor'],...entries.map(n=>[code(n.at),sourceName(n)])],selected);
 menu.onchange=()=>{if(menu.value)go(addresses.get(menu.value).at)};
 caption.append(menu,el('p','Symbols mark item anchors, not footprints. Use the list for overlapping items.','anchor-note'));
}
const levelTitle=(b,i)=>b.id==='266146886'?['Sitting room and kitchen','Bedroom and bath','Workroom'][i]||floorName(i):b.name;
function show(at){
 current=addresses.get(code(at));if(!current)fail('Unknown property path.');
 let b=sites.get(current.at.building);
 $('building').value=b.id;
 const floors=b.nodes.filter(q=>depth(q.at)===2).sort((a,b)=>a.at.level-b.at.level);
 const level=at.level??floors[0]?.at.level;
 const rows=(d,check)=>b.nodes.filter(q=>depth(q.at)===d&&check(q.at));
 const choices=(id,empty,list)=>{const target=$(id);
  options(target,[['',empty],...list.map(q=>[q.at[id],sourceName(q)])],at[id]);target.disabled=!list.length};
 choices('level','Whole building',floors);
 choices('room','Whole floor',rows(3,q=>q.level===at.level));
 choices('object','Whole room',rows(4,q=>q.level===at.level&&q.room===at.room));
 choices('part','Whole object',rows(5,q=>q.level===at.level&&q.room===at.room&&q.object===at.object));
 $('partrow').hidden=$('part').disabled;
 $('floortop').textContent=level==null?'Mapped address':floorName(level)+' · '+b.nodes.filter(n=>depth(n.at)===4&&n.at.level===level).length+' objects';
 $('floorname').textContent=level==null?b.name:levelTitle(b,level);
 $('floorbuttons').replaceChildren(...floors.map(q=>{const btn=button(q.at.level===0?'G':String(q.at.level),()=>go(q.at));
  btn.setAttribute('aria-label',floorName(q.at.level));btn.setAttribute('aria-pressed',String(level===q.at.level));return btn}));
 if(level==null){$('plan').replaceChildren(el('p','No interior plan is attached. Building tags remain available.','warning'))}
 else{
  window.drawPropertyPlan($('plan'),b,level,at,go);
  decoratePlan(b,level);
 }
 const note=el('span',b.note);
 $('source').replaceChildren(el('b','Source · '+(b.id==='266146886'?'21 Beaver Street furnished model':b.source)+' · '+trimId(b.id)),note);
 if(!floors.length||b.geometry?.plan?.endsWith('bay-market')){
  $('source').append(el('p',floors.length?'Retail plan. A proposed address does not establish a home or job.':'Catalog address only. No interior or resident assignment is established.','anchor-note'));
 }
 const trail=$('trail');trail.replaceChildren();
 for(let n=1;n<=depth(at);n++){
  let step=addresses.get(code(prefix(at,n)));
  if(n>1)trail.append(document.createTextNode(' / '));
  trail.append(n===depth(at)?el('span',sourceName(step)):button(sourceName(step),()=>go(step.at)));
 }
 $('type').textContent=['','Building','Floor',current.kind==='storey_coverage'?'Storey group':'Room','Object','Moving part'][depth(at)];
 $('target').textContent=sourceName(current);
 $('asset').textContent=[current.asset||'',current.at.object||'',current.at.part||''].filter(Boolean).join(' · ')||
  (current.plan?(current.plan.length>26?'Model '+current.plan.slice(0,12)+'…':'Plan '+current.plan):'Building record '+at.building);
 drawControls();
}
function go(at){
 show(at);
 status('draft',edits.size?edits.size+' unfinished '+(edits.size===1?'edit is':'edits are')+' listed below. Save each tag to include it in exports.':'Changes stay in this browser until you export or save to the sandbox.');
}
function drawSaved(){
 $('undo').disabled=!undo.length;$('total').textContent=String(doc.tags.length);
 $('saved').replaceChildren();
 for(const [id,edit]of edits){
  const node=addresses.get(id), b=button('',()=>go(node.at));
  b.append(el('strong','Unsaved · '+(edit.category||sourceName(node))),el('small',describe(node)));
  $('saved').append(b);
 }
 if(!doc.tags.length&&!edits.size)$('saved').append(el('p','Choose a building, floor, room or object. Your saved rules will appear here.','note'));
 for(const t of doc.tags){
  if(edits.has(code(t.at)))continue;
  const node=addresses.get(code(t.at)), b=button('',()=>go(t.at));
  b.append(el('strong',t.category||sourceName(node)),el('small',describe(node)),el('small',[tidy(t.access||'inherit'),names.get(who(t.owner)),t.actions?.map(a=>actionNames[a]).join(', ')].filter(Boolean).join(' · ')));
  $('saved').append(b);
 }
}
function replaceTag(t){
 const id=code(current.at),next={...doc,tags:doc.tags.slice()};
 const i=doc.tags.findIndex(q=>code(q.at)===id);
 if(i>=0)next.tags.splice(i,1);
 if(t)next.tags.splice(i<0?next.tags.length:i,0,t);
 return next;
}
for(const a of roster)option($('actor'),a.resident,'Resident '+a.resident);
options($('owner'),[['','No owner'],...names],'');
options($('building'),data.buildings.map(b=>[b.id,b.name]),data.buildings[0].id);
for(const [j,id]of keys.entries())$(id).onchange=()=>{
 const at=prefix(current.at,j);
 if($(id).value!=='')at[id]=id==='level'?Number($(id).value):$(id).value;
 go(at);
};
$('owner').onchange=()=>{if($('owner').value&&$('access').value==='inherit')$('access').value='private';syncHelp();markEdit()};
$('access').onchange=()=>{syncHelp();markEdit()};
for(const id of ['mass','hands','grip-x','grip-y','grip-z','category'])$(id).oninput=markEdit;
$('actor').onchange=preview;$('check-action').onchange=preview;
$('save').onclick=()=>{try{setDoc(replaceTag(rule()),'saved','Tag saved to this browser. The shared game is unchanged.')}catch(e){status('error',e.message)}};
$('remove').onclick=()=>setDoc(replaceTag(null),'saved','Tag removed. The source is unchanged.');
$('undo').onclick=()=>{if(!undo.length)return;doc=undo.pop();savedIndex();drawSaved();drawControls();persist('saved','Last saved change undone.')};
function download(value,name){
 const file=new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'});
 let a=document.createElement('a');a.href=URL.createObjectURL(file);a.download=name+'.json';
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
$('export').onclick=()=>{
 download(doc,fileName);
 if(edits.size)status('draft','Exported saved tags only. Save the unfinished edits to include them.');
};
$('import').onchange=async(e)=>{
 let file=e.target.files[0];if(!file)return;
 try{ok(file.size<=4194304,'Maximum file size is 4 MiB.');const text=await file.text();
 const next=validate(JSON.parse(text));ok(!edits.size,'Save or discard unfinished edits before importing.');
 setDoc(next,'imported','Imported '+next.tags.length+' rules for this save.');}
 catch(e){status('error',e.message)}finally{$('import').value=''}
};
if(local){
 const btn=$('publish');btn.hidden=false;
 btn.onclick=async()=>{
  try{
   ok(!edits.size,'Save or discard all unfinished edits before publishing.');
   ok(serverRevision&&data.session,'Reload from the sandbox to get the latest revision.');
   btn.disabled=true;
   const sent=doc, oldKey=revisionKey();
   const res=await fetch('/publish',{method:'POST',headers:{'content-type':'application/json','x-property-session':data.session},body:JSON.stringify({revision:serverRevision,document:sent})});
   const outcome=await res.json();
   ok(res.ok,outcome.error||'Native verification failed.');
   ok(typeof outcome.revision==='string'&&outcome.revision,'Missing revision. Reload before publishing again.');
   serverRevision=outcome.revision;
   // Only retire our own draft, never one changed by another tab during the request.
   if(oldKey!==revisionKey()){
    try{
     if(localStorage.getItem(oldKey)===JSON.stringify(doc))localStorage.removeItem(oldKey);
     sessionStorage.removeItem(oldKey);
    }catch{}
   }
   storeEdits();
   if(doc!==sent)persist('draft','The earlier version was published. Your newer saved edits still need publishing.');
   else status('saved','Native check passed. Saved '+sent.tags.length+' tags to the isolated sandbox.'+(edits.size?' Unfinished edits remain in this tab.':''));
  }
  catch(e){status('error',e.message)}finally{btn.disabled=false}
 };
}
function restoreEdits(){
 const raw=sessionStorage.getItem(revisionKey());
 if(!raw)return;
 const snapshot=JSON.parse(raw);
 validateRoster(snapshot.actors);
 const pending=new Map(snapshot.edits);
 for(const [id,edit]of pending){
  const node=addresses.get(id);
  ok(node&&['inherit','public','private','locked'].includes(edit.access)
   &&(!edit.owner||names.has(edit.owner))&&typeof edit.category==='string'
   &&Array.isArray(edit.actions)&&edit.actions.every(a=>afford(node).includes(a))
   &&Array.isArray(edit.pickup)&&edit.pickup.length===pickupFields.length
   &&edit.pickup.every(v=>typeof v==='string')&&['','1','2'].includes(edit.pickup[1])
   &&fields.every(k=>Array.isArray(edit.grants[k])&&edit.grants[k].every(p=>names.has(p)
   &&(k!=='workers'||p.startsWith('resident:')))&&(k==='allow'||node.at.object==null||!edit.grants[k].length)),
   'An unfinished edit no longer matches this inventory.');
 }
 for(const [id,edit]of pending)edits.set(id,edit);
}
function restoreDraft(){
 const raw=localStorage.getItem(revisionKey());
 if(raw)doc=validate(JSON.parse(raw));
 if(!local)return;
 const baseline=JSON.stringify(data.document);
 for(const key of Object.keys(localStorage)){
  if(!key.startsWith(fileName+'.')||key===revisionKey())continue;
  const old=localStorage.getItem(key);
  if(!old||old===baseline)continue;
  let previous;
  try{previous=validate(JSON.parse(old))}catch{continue}
  const revision=key.slice(fileName.length+1);
  const recover=button('Download earlier draft · '+revision.slice(0,10),()=>download(previous,fileName+'.earlier'));
  recover.dataset.testid='recovery';
  if(!recovery.childElementCount)recovery.append(el('p','The published version changed. Review older drafts separately before importing.'));
  recovery.append(recover);
 }
}
try{restoreDraft();restoreEdits()}catch(e){readError='The local draft was unavailable. '+e.message}
$('world').textContent=scope.map.toUpperCase()+' · Save '+scope.world+' · Population '+scope.seed;
$('description').textContent='Propose homes, workplaces and access rules. Tags stay in this sandbox and do not change the shared save.';
document.querySelector('.actions h3').textContent='Actions in this draft';
$('limits').replaceChildren(...[
 'These are installed source records. The roster contains '+roster.length+' residents from the local simulation. Ownership starts unassigned. Resident numbers belong to one population, map and save.',
 'The house uses model coordinates and a measured floor outline for each storey. Storey groups include landings. The café template is listed only against its authored building IDs. Measured chairs require a matching live placement.',
 'An address without an interior can carry an assignment. A real route and a loaded place are needed for physical use. A disabled capability stays blocked even when a tag requests it.',
 'Saving a tag updates a draft. Export keeps a portable JSON file. The local server can verify this file in the native simulator and save a separate sandbox copy. The shared game and original assets remain untouched.'
].map(line=>el('p',line)));
savedIndex();drawSaved();show(edits.size?addresses.get(edits.keys().next().value).at:data.buildings[0].nodes[0].at);
status(readError?'error':'draft',readError||(edits.size?'Unfinished edits restored. Save each tag to include it in exports.':'Save a tag to update the local draft.'));
})();
