"use strict";

// The street plan supplies the base map and camera. This layer owns only the
// selected sweep, its controls and the tested hatchback outline.
window.compactPlan = (() => {
  const ns = "http://www.w3.org/2000/svg";
  const green = "#125947";
  const orange = "#b9441e";
  const site = id => window.compactTurns?.sites[id];

  function node(parent, tag, text) {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    parent.appendChild(el);
    return el;
  }

  function draw(parent, tag, attrs) {
    const el = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    parent.appendChild(el);
    return el;
  }

  function camera(svg, route, fit) {
    const xy = route.path.map(([, x, y]) => [x / 1000, y / 1000]);
    for (const bar of route.bars) xy.push(...bar.points);
    const xs = xy.map(p => p[0]), ys = xy.map(p => p[1]);
    const l = Math.min(...xs), r = Math.max(...xs);
    const t = Math.min(...ys), b = Math.max(...ys);
    const aspect = svg.clientWidth / Math.max(1, svg.clientHeight);
    fit([(l+r)/2, (t+b)/2], Math.max(18, r-l+11, (b-t+11)*aspect));
  }

  function vehicle(group) {
    const car = draw(group, "g", {"aria-hidden": "true"});
    const shape = window.compactTurns.shape;
    for (const [part, coords] of Object.entries(shape)) {
      draw(car, "polygon", {
        points: coords.map(p => p.join(",")).join(" "),
        fill: part === "shell" ? "#fffdf5" : "#164234",
        stroke: "#164234", "stroke-width": .055, "stroke-linejoin": "round"
      });
    }
    // A dark cabin, windscreen and headlights indicate the nose of the car.
    draw(car, "rect", {x: .15, y: -.72, width: 2.23, height: 1.44, rx: .26, fill: green});
    draw(car, "path", {d: "M1.73 -.62L2.19 -.52V.52L1.73 .62Z", fill: "#b0d3cb"});
    draw(car, "path", {d: "M3.14 -.68H3.32V-.37H3.14ZM3.14 .37H3.32V.68H3.14Z", fill: "#ef662a"});
    return car;
  }

  function pose(car, path, distance) {
    // Station in millimetres, coordinates in millimetres, continuous yaw
    // in units of 0.0001 radian. Interpolate within a verified interval.
    let lo = 0, hi = path.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (path[mid][0] <= distance) lo = mid;
      else hi = mid;
    }
    const a = path[lo], b = path[hi];
    const f = (distance - a[0]) / (b[0] - a[0]);
    const at = i => a[i] + (b[i] - a[i]) * f;
    car.setAttribute("transform", "translate(" + at(1)/1000 + " " + at(2)/1000 +
                     ") rotate(" + at(3)*.018/Math.PI + ")");
  }

  function showRoute(group, route) {
    group.replaceChildren();
    for (const bar of route.bars) {
      const points = bar.points.map(p => p.join(",")).join(" ");
      const attrs = {points, stroke: orange, "stroke-width": bar.width || .22};
      if (bar.kind !== "paint") attrs["stroke-dasharray"] = ".36 .21";
      draw(group, "polyline", attrs);
    }
    const points = route.path.map(([, x, y]) => x/1000 + "," + y/1000).join(" ");
    for (const [stroke, width] of [["#fffefa", .65], [green, .32]]) {
      draw(group, "polyline", {points, fill: "none", stroke, "stroke-width": width,
                               "stroke-linejoin": "round", "stroke-linecap": "round"});
    }
    for (const i of [0, route.path.length-1]) {
      const [, x, y] = route.path[i];
      draw(group, "circle", {cx: x/1000, cy: y/1000, r: .49, fill: "#fffdf5",
                              stroke: green, "stroke-width": .15});
    }
    return vehicle(group);
  }

  function legend(route) {
    const key = document.getElementById("plan-key");
    key.replaceChildren();
    const add = (name, color, dashed) => {
      const item = node(key, "span");
      const line = node(item, "i");
      line.style.background = dashed ? "repeating-linear-gradient(90deg," + color +
        " 0 4px,transparent 4px 6px)" : color;
      item.append(name);
    };
    add("Rear axle", green);
    if (route.bars.some(b => b.kind === "paint")) add("Painted bar", orange);
    if (route.bars.some(b => b.kind !== "paint")) add("Control line", orange, true);
  }

  function paint({id, svg, info, fit}) {
    const {routes} = site(id);
    const group = draw(svg, "g", {"pointer-events": "none"});
    info.replaceChildren();
    let current = routes[0];
    const refit = () => camera(svg, current, fit);
    const title = node(info, "h3");
    const buttons = [];
    if (routes.length > 1) {
      const choices = node(info, "div");
      choices.setAttribute("role", "group");
      choices.setAttribute("aria-label", "Choose a U-turn");
      choices.style.cssText = "display:flex;gap:6px;margin:10px 0 14px";
      routes.forEach((route, i) => {
        const b = node(choices, "button", route.name.split(" ")[0]);
        b.type = "button";
        b.style.cssText = "border:1px solid #a6b7ae;border-radius:18px;padding:8px 12px;font-size:13px;font-weight:600";
        b.onclick = () => select(i);
        buttons.push(b);
      });
    }
    const heading = node(info, "p");
    const label = node(info, "label");
    label.style.cssText = "display:flex;justify-content:space-between;gap:8px;font-size:14px;font-weight:600";
    label.htmlFor = "compact-position";
    node(label, "span", "Position");
    const readout = node(label, "span");
    readout.style.fontVariantNumeric = "tabular-nums";
    const slider = node(info, "input");
    slider.id = label.htmlFor;
    slider.type = "range";
    slider.min = 0;
    slider.max = 1000;
    slider.style.cssText = "width:100%;height:36px;margin:0;accent-color:#125947";
    const instructions = node(info, "p");
    const tail = node(info, "p");
    document.getElementById("plan-origin").textContent =
      "The outline includes both mirrors. Drag the slider to follow the tested path.";

    function select(i) {
      current = routes[i];
      buttons.forEach((b, j) => {
        b.setAttribute("aria-pressed", String(i === j));
        b.style.background = i === j ? green : "transparent";
        b.style.color = i === j ? "white" : green;
      });
      title.textContent = current.name;
      heading.textContent = "Compact hatchback \u00b7 " + current.speed + " m/s";
      legend(current);
      const car = showRoute(group, current);
      const last = current.path.at(-1)[0];
      slider.value = 0;
      slider.oninput = () => {
        const mm = last * Number(slider.value) / 1000;
        const distance = (mm / 1000).toFixed(1) + " of " + (last / 1000).toFixed(1) + " m";
        readout.textContent = distance;
        slider.setAttribute("aria-valuetext", distance);
        pose(car, current.path, mm);
      };
      slider.oninput();
      const cm = n => (n / 10).toFixed(1) + " cm";
      instructions.textContent = current.stop
        ? (current.allWay ? "Stop and yield at the all-way stop. " : "Stop and yield. ") +
          "The nose starts " + cm(current.entryMM) + " before the " +
          (current.allWay ? "painted bar." : "entry line.")
        : "Yield to conflicting traffic before turning.";
      tail.textContent = current.signal
        ? "Hold " + cm(current.exitMM) + " before the signal line until straight-through green."
        : "The next stop is " + (current.exitMM / 1000).toFixed(1) + " m beyond the nose.";
      refit();
    }
    select(0);
    return refit;
  }

  return {has: (id, mesh) => !!site(id) && site(id).mesh === mesh, paint};
})();
