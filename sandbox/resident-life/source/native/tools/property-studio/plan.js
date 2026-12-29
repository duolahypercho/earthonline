// Local property inventory. Coordinates are authored plan metres, with +Y
// towards the back of the plan. A dot is an anchor, never an item footprint.
(() => {
  'use strict';
  const teal = '#123e42', copper = '#b95c32', paper = '#f6f4ef';
  const views = new WeakMap();
  const svgNS = 'http://www.w3.org/2000/svg';
  const point = p => Array.isArray(p) && p.length >= 2 && p.slice(0, 2).every(Number.isFinite);
  const rect = r => Array.isArray(r) && r.length === 4 && r.every(Number.isFinite)
    && r[2] > r[0] && r[3] > r[1];
  const address = at => JSON.stringify([at?.building, at?.level, at?.room, at?.object, at?.part]);
  const label = node => node.name || node.at.part || node.at.object || node.at.room;
  const meters = n => Number(n.toFixed(3)) + ' m';

  function element(parent, name, attrs = {}, text) {
    const el = name === 'svg' || parent.namespaceURI === svgNS
      ? document.createElementNS(svgNS, name) : document.createElement(name);
    for (const [k, value] of Object.entries(attrs)) el.setAttribute(k, value);
    if (text != null) el.textContent = text;
    parent.append(el);
    return el;
  }

  function openingAxis(door, rooms) {
    if (door.axis === 'x' || door.axis === 'y') return door.axis;
    // Without an axis, a corner or a recess can be ambiguous. Only infer
    // the wall direction when the whole opening fits one orientation.
    const [x, y] = door.at;
    const half = door.width_m / 2;
    const axes = new Set();
    for (const room of rooms) {
      if (room.id !== door.from && room.id !== door.to) continue;
      for (const [a, b, c, d] of room.rects) {
        if (Math.min(Math.abs(y - b), Math.abs(y - d)) <= 0.02
          && x - half >= a - 0.001 && x + half <= c + 0.001) axes.add('y');
        if (Math.min(Math.abs(x - a), Math.abs(x - c)) <= 0.02
          && y - half >= b - 0.001 && y + half <= d + 0.001) axes.add('x');
      }
    }
    return axes.size === 1 ? axes.values().next().value : null;
  }

  window.drawPropertyPlan = function (host, building, level, selectedAddress, onSelectAddress) {
    host.replaceChildren();
    const geometry = building?.geometry;
    const floor = geometry?.levels?.find(l => l.level === level);
    const rooms = (floor?.rooms || []).map(r => ({
      ...r, rects: [r.rect, ...(r.extra_rects || [])].filter(rect)
    }));
    const inventoryOnly = () => {
      views.delete(host);
      element(host, 'p', {style: 'padding:1rem;color:#123e42;background:#f6f4ef'},
        'Inventory only. No measured floor plan is available for this level.');
    };
    if (geometry?.coordinate_space !== 'plan_metres' || geometry.building !== building?.id
      || !floor) return inventoryOnly();

    const nodes = new Map(building.nodes.filter(n => n.at.building === building.id
      && n.at.level === level).map(n => [address(n.at), n]));
    const lookup = (room, object, part) => nodes.get(address({
      building: building.id, level, room, object, part
    }));
    const selected = nodes.get(address(selectedAddress));
    const marks = new Map();
    const placed = new Map();
    function mark(node, xyz) {
      if (!node || !point(xyz)) return;
      const key = JSON.stringify(xyz.slice(0, 2));
      if (!marks.has(key)) marks.set(key, {x: xyz[0], y: -xyz[1], entries: []});
      marks.get(key).entries.push({node, xyz});
    }
    for (const p of geometry.placements || []) {
      if (p.level !== level || !['room', 'threshold'].includes(p.binding) || !point(p.at)) continue;
      const node = lookup(p.room, p.id);
      if (!node || !rooms.some(r => r.id === p.room)) continue;
      placed.set(p.id, node);
      mark(node, p.at);
    }
    for (const part of geometry.parts || []) {
      if (part.level !== level || part.handle_space !== 'plan_metres') continue;
      const parent = placed.get(part.placement);
      if (parent) mark(lookup(parent.at.room, part.placement, part.id), part.handle);
    }
    const points = [...marks.values()];
    const selectedMark = points.find(m => m.entries.some(e => e.node === selected));
    const parentMark = !selectedMark && selected?.at.part
      ? points.find(m => m.entries.some(e => e.node === placed.get(selected.at.object)))
      : null;
    const active = selectedMark || parentMark;
    const selectedRoom = rooms.find(r => r.id === selected?.at.room);
    const rects = rooms.flatMap(r => r.rects);
    if (!rects.length && !points.length) return inventoryOnly();
    const xmin = Math.min(...rects.map(r => r[0]), ...points.map(m => m.x));
    const xmax = Math.max(...rects.map(r => r[2]), ...points.map(m => m.x));
    const ymin = Math.min(...rects.map(r => -r[3]), ...points.map(m => m.y));
    const ymax = Math.max(...rects.map(r => -r[1]), ...points.map(m => m.y));
    const span = Math.max(xmax - xmin, ymax - ymin, 0.5);
    const center = [(xmin + xmax) / 2, (ymin + ymax) / 2];
    const key = JSON.stringify([building.id, geometry.plan, level, xmin, ymin, xmax, ymax]);
    const previous = views.get(host);
    const view = previous?.key === key ? previous : {key, zoom: 1, center};
    views.set(host, view);

    const base = element(host, 'div', {style: 'background:#f6f4ef;color:#123e42;min-width:0;overflow:hidden'});
    const controls = element(base, 'div', {style: 'display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;padding:.65rem'});
    const svg = element(base, 'svg', {
      role: 'group', 'aria-label': 'Floor plan. Tab to select, arrow keys to pan, plus or minus to zoom.',
      tabindex: 0, preserveAspectRatio: 'xMidYMid meet',
      style: 'display:block;width:100%;height:clamp(260px,44vh,520px);touch-action:none;user-select:none;cursor:grab'
    });
    const caption = element(base, 'div', {style: 'font-size:.85rem;line-height:1.5;padding:.6rem .9rem;overflow-wrap:anywhere'});
    if (rooms.some(r => !r.rects.length)) {
      element(caption, 'div', {}, rects.length
        ? 'Some room outlines are unavailable. Dots show measured positions.'
        : 'Measured positions only. Room outlines are unavailable.');
    }
    const status = element(caption, 'div', {'aria-live': 'polite'});
    const chooser = element(caption, 'select', {'aria-label': 'Choose item at this point',
      style: 'display:none;max-width:100%;color:#123e42;background:white;padding:.4rem'});
    const description = m => m.entries.map(({node, xyz}) => {
      const id = node.at.part || node.at.object;
      return label(node) + (label(node) === id ? '' : ' · ' + id)
        + (Number.isFinite(xyz[2]) ? ' · height ' + meters(xyz[2]) : '');
    });
    const message = active
      ? label(selected) + (parentMark ? ' · Parent placement' : '') + ' · '
        + meters(active.x) + ', ' + meters(-active.y)
      : selectedRoom ? label(selected) : 'Select a room or an item marker.';
    status.textContent = message;
    const choose = m => {
      if (m.entries.length === 1) return onSelectAddress(m.entries[0].node.at);
      chooser.replaceChildren();
      element(chooser, 'option', {value: ''}, 'Choose an item at this point');
      description(m).forEach((s, i) => element(chooser, 'option', {value: String(i)}, s));
      chooser.style.display = 'block';
      chooser.onchange = () => {
        if (chooser.value !== '') onSelectAddress(m.entries[Number(chooser.value)].node.at);
      };
      chooser.focus();
    };
    const target = (group, name, pressed, select) => {
      group.setAttribute('tabindex', '0');
      group.setAttribute('role', 'button');
      group.setAttribute('aria-label', name);
      group.setAttribute('aria-pressed', String(pressed));
      group.style.cursor = 'pointer';
      group.addEventListener('click', e => {
        if (!dragged || e.detail === 0) select();
      });
      group.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          select();
        }
      });
      group.addEventListener('focus', () => { status.textContent = name; });
      group.addEventListener('blur', () => { status.textContent = message; });
    };

    const unit = span / 390;
    const scaleLabels = [];
    for (const room of rooms) {
      if (!room.rects.length) continue;
      const node = lookup(room.id);
      const pressed = room === selectedRoom && !selected?.at.object;
      const group = element(svg, 'g');
      const title = node ? label(node) : room.id;
      element(group, 'title', {}, title + ' · ' + room.kind);
      if (node) target(group, title, pressed, () => onSelectAddress(node.at));
      const shape = room.rects.map(([a,b,c,d]) => 'M' + a + ' ' + -d + 'H' + c + 'V' + -b + 'H' + a + 'Z').join(' ');
      const color = pressed ? teal : room === selectedRoom ? '#e4eeeb'
        : room.void || room.open_to_sky ? paper : '#fffcf6';
      // Paint the combined fill over the boundary strokes. This keeps
      // adjoining rectangles of one room free of invented partitions.
      element(group, 'path', {d: shape, fill: 'none', stroke: teal, 'stroke-width': unit * 3,
        'stroke-linejoin': 'round', 'stroke-dasharray': room.void ? unit * 4 : 'none'});
      element(group, 'path', {d: shape, fill: color});
      // The selected room is already named above a single-room plan.
      // Reserve its centre for real fixture anchors and handles.
      if (rooms.length === 1 && points.length) continue;
      const [a,b,c,d] = room.rects[0];
      const text = element(group, 'text', {x: (a+c)/2, y: -(b+d)/2,
        'text-anchor': 'middle', 'dominant-baseline': 'central',
        fill: pressed ? paper : teal, 'font-weight': '600', 'pointer-events': 'none'}, title);
      scaleLabels.push({text, width: c-a, height: d-b, title});
    }
    for (const door of floor.doors || []) {
      if (!point(door.at) || !(door.width_m > 0 && Number.isFinite(door.width_m))) continue;
      const [x, y] = [door.at[0], -door.at[1]];
      const axis = openingAxis(door, rooms);
      const group = element(svg, 'g', {'pointer-events': 'none'});
      element(group, 'title', {}, [door.id, door.from + ' → ' + door.to, meters(door.width_m)].join(' · '));
      if (!axis) {
        element(group, 'circle', {cx: x, cy: y, r: 3 * unit, fill: copper});
        continue;
      }
      const dx = axis === 'y' ? door.width_m / 2 : 0;
      const dy = axis === 'x' ? door.width_m / 2 : 0;
      const line = {x1: x - dx, y1: y - dy, x2: x + dx, y2: y + dy};
      element(group, 'line', {...line, stroke: paper, 'stroke-width': 5 * unit});
      element(group, 'line', {...line, stroke: copper, 'stroke-width': 2 * unit});
      for (const sign of [-1, 1]) {
        const px = x + dx * sign, py = y + dy * sign;
        const vx = dy ? 4 * unit : 0, vy = dx ? 4 * unit : 0;
        element(group, 'line', {x1: px-vx, y1: py-vy, x2: px+vx, y2: py+vy,
          stroke: copper, 'stroke-width': 1.5 * unit});
      }
    }
    const markers = [];
    for (const m of marks.values()) {
      const group = element(svg, 'g', {transform: 'translate(' + m.x + ' ' + m.y + ')'});
      const name = description(m).join(' / ');
      element(group, 'title', {}, name);
      target(group, name, active === m, () => choose(m));
      group.addEventListener('focus', () => {
        const half = span * 0.56 / view.zoom;
        if (Math.abs(m.x - view.center[0]) > half || Math.abs(m.y - view.center[1]) > half) {
          view.center = [m.x, m.y];
          render();
        }
      });
      const hit = element(group, 'circle', {fill: 'transparent'});
      const dot = element(group, 'circle', {fill: active === m ? teal : copper, stroke: paper});
      const count = m.entries.length > 1 ? element(group, 'text', {
        'text-anchor': 'middle', 'dominant-baseline': 'central', 'font-weight': 'bold',
        fill: 'white', 'pointer-events': 'none'
      }, m.entries.length) : null;
      markers.push({hit, dot, count, active: active === m});
    }
    if (active) svg.append(markers.find(m => m.active).dot.parentNode);

    function render() {
      const size = span * 1.18 / view.zoom;
      const [x,y] = view.center;
      svg.setAttribute('viewBox', [x-size/2, y-size/2, size, size].join(' '));
      const px = size / Math.max(1, Math.min(svg.clientWidth || 390, svg.clientHeight || 390));
      for (const {hit, dot, count, active} of markers) {
        const r = (active ? 9 : count ? 7 : 4.5) * px;
        dot.setAttribute('r', r);
        dot.setAttribute('stroke-width', 1.4 * px);
        hit.setAttribute('r', Math.max(r, 12 * px));
        if (count) count.setAttribute('font-size', 9 * px);
      }
      for (const {text, width, height, title} of scaleLabels) {
        const size = Math.min(14 * px, width / (title.length * 0.65 + 1), height / 3);
        text.setAttribute('font-size', size);
        text.style.display = size < 9 * px ? 'none' : '';
      }
    }
    function zoom(factor) {
      view.zoom = Math.max(1, Math.min(12, view.zoom * factor));
      if (view.zoom === 1) view.center = center;
      render();
    }
    function pan(dx, dy) {
      view.center = [Math.max(xmin, Math.min(xmax, view.center[0] + dx)),
        Math.max(ymin, Math.min(ymax, view.center[1] + dy))];
      render();
    }
    const control = (title, text, fn) => {
      const button = element(controls, 'button', {type: 'button', title, 'aria-label': title,
        style: 'border:1px solid #b9c8c3;border-radius:6px;padding:.35rem .65rem;background:white;color:#123e42;cursor:pointer'}, text);
      button.addEventListener('click', fn);
    };
    control('Zoom out', '−', () => zoom(1/1.5));
    control('Zoom in', '+', () => zoom(1.5));
    control('Show whole floor', 'Fit', () => { view.center = center; view.zoom = 1; render(); });
    if (active) control('Zoom to selected item', 'Locate', () => {
      view.center = [active.x, active.y];
      view.zoom = Math.max(4, view.zoom);
      render();
    });
    if (rects.length) element(controls, 'span', {style: 'font-size:.8rem;margin-inline-start:auto'},
      meters(xmax-xmin) + ' × ' + meters(ymax-ymin));
    let drag = null, dragged = false;
    svg.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !e.isPrimary) return;
      dragged = false;
      drag = {x: e.clientX, y: e.clientY, id: e.pointerId};
    });
    svg.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!dragged && Math.hypot(dx,dy) < 5) return;
      if (!dragged) svg.setPointerCapture(e.pointerId);
      dragged = true;
      const scale = svg.getScreenCTM()?.a;
      if (scale > 0) pan(-dx / scale, -dy / scale);
      drag.x = e.clientX;
      drag.y = e.clientY;
    });
    for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      svg.addEventListener(event, () => { drag = null; });
    }
    svg.addEventListener('keydown', e => {
      const step = span / view.zoom / 10;
      const direction = {ArrowLeft: [-step,0], ArrowRight: [step,0], ArrowUp: [0,-step], ArrowDown: [0,step]};
      if (direction[e.key]) pan(...direction[e.key]);
      else if (e.key === '+' || e.key === '=') zoom(1.5);
      else if (e.key === '-') zoom(1/1.5);
      else return;
      e.preventDefault();
    });
    render();
    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(() => {
        if (!host.contains(svg)) observer.disconnect();
        else render();
      });
      observer.observe(svg);
    }
  };
})();
