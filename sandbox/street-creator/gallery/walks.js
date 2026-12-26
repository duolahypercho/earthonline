"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const movies = window.walks;
  const movie = $("movie");
  const topics = [
    ["Fulton", "Room for two cars",
     "The opening between curbs measured 0.76 m in the first scene. Rebuilding the junction around its surveyed crossings opened it to 6.86 m. Two sedans fit side by side through the bend.", "01", 48],
    ["Powell", "One lane on Stone Street",
     "The first layout gave this one-way street 12.19 m of roadway. The narrowest span between the mapped curbs is 3.02 m. At the test position the sedan has 42 cm to each curb at its mirrors.", "02", 34],
    ["Guerrero", "Fewer posts on the island",
     "City records place two of the signs 100 and 200 feet east of the corner. They now stand there. The Guerrero street name and the no-U-turn plate share a pole and face opposite approaches.", "05", 46],
    ["Sloat", "Concrete to the storefront",
     "The sidewalk meets the shop wall without a strip of exposed soil. The STOP sign and its ALL WAY plaque now share a post, with 50 mm between the two panels.", "06", 60],
    ["Forest Hill", "Paths to the doors",
     "A concrete approach crosses the setback to the entrance. Across the road, the hillside trail uses compacted surfacing and a graded shoulder. The reference views below show both at adult scale.", "03", 24],
    ["Geary", "A clear walking line",
     "A residential cart stood in the walking line beyond the end of the route. Carts now need a nearby building frontage and a clear path past them.", "04", 50]
  ];
  const fits = [
    ["matched-cars","Fulton","Two sedans fit side by side in 6.86 m. With 2 cm added around each car, the smallest gap is 82 cm."],
    ["stone-fit","Powell · Stone Street","A sedan fits the 3.02 m one-way lane with 42 cm to each curb at the mirrors. Its nose stops 31 cm short of the bar."],
    ["bus-wide","Forest Hill","In the simulated turn the tires stay 5.9 cm from the pavement edge. The lower body comes within 2.3 cm, so the turn needs review."],
    ["geary-fit","Geary","The service passage leaves 3.31 m of headroom above the sedan and about 39 cm on each side within its lane."],
    ["guerrero-fit","Guerrero","On the outer bend the sedan clears the white stripe by 16 cm and the bike lane by 24 cm."],
    ["sloat-fit","Sloat","Westbound, the sedan stays 58 cm clear of the green bike lane. The nearest stripe is 50 cm away."]
  ];
  const details = [
    ["two-cars","Fulton at eye level","Two full-size sedans use the one-way approach together. Each measures 218.5 cm across the mirrors."],
    ["car-width","Through the bend","At their closest, the sedans have 82.3 cm between their safety outlines. The full swept paths stay 44.1 cm apart."],
    ["bus-eye","The station entrance","The 12.70 m bus follows the station turn. Its overall width is 3.01 m."],
    ["bus-sign","Bus access","The exception plate sits below DO NOT ENTER on the same pole."],
    ["stop","STOP and ALL WAY","The STOP sign and its ALL WAY plaque share a post at Sloat and 47th Avenue."],
    ["door","Front entrance","A 1.70 m adult stands on a 1.52 m concrete path."],
    ["trail","Hillside trail","The compacted path is 1.80 m wide here."],
    ["turn","Turn restrictions","The street name sits between the left-turn yield sign and the evening restriction at Guerrero."],
    ["bus-route","Geary bus lanes","A marked lane along the 38 and 38R corridor."],
    ["tram","Streetcar boarding","The tracks and raised boarding area at Wawona."],
    ["stop-flag","Transit stop","The stop flag identifies the service at this curb."],
    ["public-stairs","Steps at Powell","Two adjacent mapped paths share the center handrail. The steps connect to a level landing."],
    ["pedestrian-plate","Crossing instructions","The signal and bilingual crossing instructions use one pole."],
    ["island-yield","Geary pedestrian refuge","The 30 × 91 cm panel mounts on a low flexible base."],
    ["passage","Geary service passage","The two one-way service lanes pass under a roof. The lowest measured clearance from the road is 4.70 m."],
    ["load-left","Passenger loading","The arrow points left toward the five-minute loading zone."],
    ["load-right","Other end of the zone","The matching plate points right toward the same loading area."],
    ["shared-head","Guerrero pedestrian signal","The street name sits 5 cm above the pedestrian head on the same pole."]
  ];
  let active = null;
  let sequence = 0;
  let request = 0;
  const steps = [...document.querySelectorAll(".steps button")];
  const setButtons = (holder, index) => {
    [...$(holder).children].forEach((x,i) => x.setAttribute("aria-pressed", String(i === index)));
  };
  function drawMap() {
    const svg = $("drawing");
    const map = active.layers;
    const colors = {building:"#b9c2b3",green:"#abc4a0",road:"#faf9f4",pave:"#e5e5d9",bike:"#8bbfa6",stripe:"#acb5a6"};
    svg.setAttribute("viewBox",active.view);
    svg.setAttribute("preserveAspectRatio","xMidYMid meet");
    svg.setAttribute("aria-label","North-up map of the " + active.name + " route");
    const terrain = Object.entries(colors).map(([group,color]) =>
      map[group] ? '<path fill-rule="evenodd" fill="'+color+'" d="'+map[group]+'"/>' : "").join("");
    const path = "M" + active.xy.map(p => p.join(",")).join(" ");
    svg.innerHTML = terrain +
      '<path d="'+path+'" stroke="#ffffff" fill="none" stroke-linecap="round" stroke-width="3.2"/>' +
      '<path d="'+path+'" stroke="#e14b1c" fill="none" stroke-linecap="round" stroke-width="1.7"/>' +
      '<circle id="at" r="3.1" fill="#153c32" stroke="white" stroke-width="1.1"/>';
  }
  function track() {
    if (!active) return;
    const t = movie.currentTime || 0;
    const index = Math.min(active.xy.length - 1, t * 6);
    const at = Math.floor(index);
    const now = active.xy[at], next = active.xy[at+1] || now;
    $("at").setAttribute("cx",now[0] + (next[0] - now[0]) * (index-at));
    $("at").setAttribute("cy",now[1] + (next[1] - now[1]) * (index-at));
    const step = t < active.entry ? 0 : (t < active.exit ? 1 : 2);
    steps.forEach((b,i) => {
      const value = String(i === step);
      if (b.getAttribute("aria-current") !== value) b.setAttribute("aria-current",value);
    });
  }
  function animate() {
    track();
    if (!movie.paused && !movie.ended) request = requestAnimationFrame(animate);
  }
  function play() {
    movie.play().catch(() => {
      if (movie.paused && !movie.error) $("start").hidden = false;
    });
  }
  function playSeries(n) {
    sequence = n;
    $("all").setAttribute("aria-pressed",String(n>0));
    $("all").innerHTML = n>0 ? "Stop series <span>■</span>" : "Play all <span>▶</span>";
  }
  function dimensions(check) {
    $("dimensions").hidden = !check;
    if (!check) return;
    for (const key of ["walk","ramp"]) {
      const [width, frame] = check[key];
      const button = $("inspect-" + key);
      button.querySelector("b").textContent = width.toFixed(2)+" m";
      button.onclick = () => {
        playSeries(0);
        movie.pause();
        movie.currentTime = (frame - 1)/30;
        $("start").hidden = true;
        movie.scrollIntoView({block:"center"});
      };
    }
    $("entry-count").textContent = check.doors;
    $("to-curb").textContent = check.to_curb+" connect to a curb";
    $("face-count").textContent = check.signs;
    $("post-count").textContent = "On "+check.posts+" supports";
    $("patch-size").textContent = check.size.toFixed(1)+" MiB";
  }
  function select(index, autoplay) {
    movie.pause();
    const a = active = movies[index];
    $("title").textContent = a.name;
    $("number").textContent = a.number;
    $("cross-street").textContent = a.cross;
    $("file").href = "media/"+a.id+".mp4";
    $("file").setAttribute("aria-label","Open the "+a.name+" MP4");
    $("route-title").textContent = a.road;
    $("route-text").textContent = a.description;
    $("measurements").textContent = a.length.toFixed(1)+" m walk   ·   "+a.crossing.toFixed(1)+" m crossing   ·   1.60 m eye height";
    $("start").hidden = false;
    $("unavailable").hidden = true;
    movie.setAttribute("aria-label",a.name + " walkthrough at "+a.cross);
    movie.poster = "media/"+a.id+".jpg";
    movie.src = "media/"+a.id+".mp4";
    steps.forEach(b => {
      const at = a[b.dataset.time] || 0;
      b.querySelector("time").textContent = "0:"+String(Math.floor(at)).padStart(2,"0");
      b.onclick = () => { movie.currentTime = at; play(); };
    });
    dimensions(a.checked);
    drawMap();
    $("see-plan").dataset.site = a.id;
    setButtons("choices",index);
    track();
    if (autoplay) play();
  }
  movies.forEach((item,i) => {
    const b = document.createElement("button");
    b.className = "choice";
    b.innerHTML = '<img alt="" src="media/'+item.id+'-thumb.jpg"><span><strong>'+item.name+
       '</strong><small>'+item.cross+'</small></span><span class="idx">'+item.number+'</span>';
    b.onclick = () => {
      playSeries(0);
      if (active !== item) select(i,true);
      else if (movie.paused) play();
      else movie.pause();
      if (matchMedia("(max-width:800px)").matches) movie.scrollIntoView({block:"center"});
    };
    $("choices").appendChild(b);
  });
  $("all").onclick = () => {
    if (sequence) { playSeries(0); movie.pause(); return; }
    playSeries(movies.length); select(0,true);
    movie.scrollIntoView({block:"center"});
  };
  $("start").onclick = play;
  const demos=[$("car-film"),$("bus-film")];
  demos.forEach(clip => clip.addEventListener("play", () => {
    movie.pause();
    demos.forEach(other=>{ if(other!==clip)other.pause(); });
  }));
  movie.addEventListener("play",() => {
    demos.forEach(clip=>clip.pause());
    $("start").hidden = true;
    cancelAnimationFrame(request);
    animate();
  });
  movie.addEventListener("pause",() => { cancelAnimationFrame(request); track(); });
  movie.addEventListener("seeked",track);
  movie.addEventListener("error",() => {
    $("unavailable").hidden = false;
    $("start").hidden = true;
    playSeries(0);
  });
  movie.addEventListener("ended",() => {
    if (sequence > 1) {
      sequence--;
      select((movies.indexOf(active)+1)%movies.length,true);
    } else {
      $("start").hidden = false;
      playSeries(0);
    }
  });
  function divider() { $("pair").style.setProperty("--cut",$("slider").value+"%"); }
  function placeCars(on) {
    const b = $("show-cars");
    b.setAttribute("aria-pressed", String(on));
    const single=b.dataset.street==="02";
    b.textContent = (on?"Hide ":"Show ")+(single?"sedan":"both cars");
    const source = on ? "media/"+(single?"stone-fit":"matched-cars")+".jpg" : "media/detail-"+b.dataset.street+"-after.jpg";
    $("after").src = $("right-image").href = source;
    $("after").alt = single
      ? on ? "One sedan between the curbs of Stone Street" : "Stone Street after the correction"
      : on ? "Two sedans side by side at the rebuilt Fulton entrance" : "Fulton after the correction";
    if (on && Number($("slider").value)>42) {
      $("slider").value = 42;
      divider();
    }
  }
  $("show-cars").onclick = () => placeCars($("show-cars").getAttribute("aria-pressed") !== "true");
  function viewHeight(number, standing) {
    const button = $("stand");
    button.setAttribute("aria-pressed",String(standing));
    button.textContent = standing ? "Compare" : "Eye level";
    $("pair").classList.toggle("standing", standing);
    $("slider").disabled = standing;
    $("pair").querySelector(".after").textContent = standing ? "1.60 m eye height" : "After";
    $("right-image").textContent = standing ? "Full view ↗" : "Full after ↗";
    const mode = standing ? "standing" : "after";
    const source = "media/detail-"+number+"-"+mode+".jpg";
    $("after").src = $("right-image").href = source;
    $("after").alt = $("issue").textContent + (standing
      ? " from 1.60 m above the revised pavement" : " from the original camera position");
  }
  function compare(index) {
    const [name,title,fix,number,cut] = topics[index];
    setButtons("topics",index);
    $("issue").textContent = title;
    $("solution").textContent = fix;
    for (const side of ["before","after"]) {
      const source = "media/detail-"+number+"-"+side+".jpg";
      $(side).src = source;
      $(side).alt = name + (side === "before" ? " before the correction" : " after the correction");
      $(side === "before" ? "left-image" : "right-image").href = source;
    }
    $("show-cars").dataset.street = number;
    $("show-cars").hidden = !["01","02"].includes(number);
    viewHeight(number, false);
    $("stand").hidden = !["03","04","05","06"].includes(number);
    $("stand").onclick = () => viewHeight(number,$("stand").getAttribute("aria-pressed") !== "true");
    if (!$("show-cars").hidden) placeCars(false);
    $("slider").value = cut;
    divider();
  }
  topics.forEach(([name],i) => {
    const b = document.createElement("button");
    b.textContent = name;
    b.onclick = () => compare(i);
    $("topics").appendChild(b);
  });
  $("slider").oninput = divider;
  const dialog = $("zoom");
  function addPhoto(holder, [id,title,caption], n) {
    const b = document.createElement("button"), url = "media/"+id+".jpg";
    b.className = "photo";
    b.innerHTML = '<img alt="" loading="lazy" src="media/'+id+'-thumb.jpg"><strong>'+title+' ↗</strong><span>'+caption+'</span>';
    if (holder==="inspections") {
      const number=document.createElement("small");
      number.textContent=movies[n].number;
      b.querySelector("strong").prepend(number);
      b.setAttribute("aria-haspopup","dialog");
    }
    b.onclick = () => {
      movie.pause();
      demos.forEach(clip=>clip.pause());
      $("large").src = url;
      $("large").alt = title;
      $("caption").textContent = caption;
      if (dialog.showModal) dialog.showModal();
      else location.href = url;
    };
    $(holder).appendChild(b);
  }
  details.forEach(item => addPhoto("details",item));
  fits.forEach((item,i) => addPhoto("inspections",item,i));
  $("see-fit").onclick = () => $("inspections").children[movies.indexOf(active)].click();
  $("dismiss").onclick = () => dialog.close();
  dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
  const fromLink = movies.findIndex(r => "#"+r.id === location.hash);
  select(fromLink >= 0 ? fromLink : 0, false);
  const frame=Number(new URLSearchParams(location.search).get("frame"));
  if (fromLink >= 0 && Number.isInteger(frame) && frame >= 1 && frame <= 1800) {
    const seekToFinding=()=>{
      if(active!==movies[fromLink])return;
      movie.currentTime=(frame-1)/30;
      $("start").hidden=true;
    };
    if(movie.readyState>=1)seekToFinding();
    else movie.addEventListener("loadedmetadata",seekToFinding,{once:true});
  }
  compare(0);
})();
